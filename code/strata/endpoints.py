from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import rankdata

from .records import FloatArray


def vector(values: ArrayLike) -> FloatArray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or not array.size or not np.isfinite(array).all():
        raise ValueError("Expected a nonempty finite vector")
    return array


def probability(values: ArrayLike) -> FloatArray:
    array = vector(values)
    if np.any((array < 0) | (array > 1)):
        raise ValueError("Probability outside the unit interval")
    return array


@dataclass(frozen=True)
class Endpoint:
    y: FloatArray
    p: FloatArray

    @classmethod
    def paired(cls, truth: ArrayLike, scores: ArrayLike) -> Endpoint:
        y, p = vector(truth), probability(scores)
        if y.shape != p.shape or not np.isin(y, (0, 1)).all():
            raise ValueError("Expected matched pathology and probabilities")
        return cls(y, p)

    @property
    def positives(self) -> int:
        return int(self.y.sum())

    def discriminate(self) -> float:
        n1 = self.positives
        n0 = self.y.size - n1
        if n0 * n1 == 0:
            raise ValueError("AUROC requires both pathology classes")
        ranks = rankdata(self.p)
        u = ranks[self.y == 1].sum() - n1 * (n1 + 1) / 2
        return float(u / (n0 * n1))

    def precision_recall(self) -> float:
        if self.positives == 0:
            raise ValueError("Precision-recall requires positive examples")
        order = np.argsort(-self.p, kind="stable")
        labels = self.y[order]
        ends = np.r_[np.nonzero(np.diff(self.p[order]))[0], self.y.size - 1]
        tp = np.cumsum(labels)[ends]
        precision = tp / (1 + ends)
        recall = tp / self.positives
        return float(np.dot(np.diff(recall, prepend=0), precision))

    def select(self, indices: ArrayLike) -> Endpoint:
        index = np.asarray(indices)
        return Endpoint.paired(self.y[index], self.p[index])

    def calls(self, threshold: float) -> Confusion:
        if not 0 <= threshold <= 1:
            raise ValueError("Invalid decision threshold")
        positive = self.y == 1
        flag = self.p >= threshold
        return Confusion(
            int(np.sum(positive & flag)),
            int(np.sum(~positive & flag)),
            int(np.sum(~positive & ~flag)),
            int(np.sum(positive & ~flag)),
        )

    def bins(self, count: int = 6) -> list[CalibrationBin]:
        if count < 1:
            raise ValueError("At least one bin required")
        low, high = float(self.p.min()), float(self.p.max())
        edges = np.linspace(low, high, count + 1)
        membership = np.searchsorted(edges[1:-1], self.p, side="right")
        result = []
        for i in range(count):
            in_bin = membership == i
            if in_bin.any():
                result.append(
                    CalibrationBin(
                        float(edges[i]),
                        float(edges[i + 1]),
                        int(in_bin.sum()),
                        float(self.p[in_bin].mean()),
                        float(self.y[in_bin].mean()),
                    )
                )
            else:
                result.append(CalibrationBin(float(edges[i]), float(edges[i + 1]), 0, None, None))
        return result

    def calibration_error(self) -> float:
        error = sum(
            b.n * abs(b.score - b.fraction)
            for b in self.bins()
            if b.score is not None and b.fraction is not None
        )
        return error / self.y.size

    def calibration_line(self) -> tuple[float, float]:
        if self.p.min() == self.p.max() or self.y.min() == self.y.max():
            raise ValueError("Calibration fit is unidentifiable")
        pos, neg = self.p[self.y == 1], self.p[self.y == 0]
        if pos.min() >= neg.max() or neg.min() >= pos.max():
            raise ValueError("Unpenalised calibration fit has separation")
        x = logit(self.p.clip(1e-12, 1 - 1e-12))
        design = np.column_stack([np.ones_like(x), x])

        def objective(coef: FloatArray) -> tuple[float, FloatArray]:
            fit = design @ coef
            loss = np.logaddexp(0, fit).sum() - self.y @ fit
            return float(loss), design.T @ (expit(fit) - self.y)

        result = minimize(objective, np.array([0.0, 1.0]), method="BFGS", jac=True)
        if not result.success:
            raise ValueError("Calibration fit did not converge")
        return float(result.x[0]), float(result.x[1])

    def utility(self, threshold: float) -> dict[str, float]:
        if not 0 < threshold < 1:
            raise ValueError("Net benefit requires finite positive odds")
        call = self.calls(threshold)
        odds = threshold / (1 - threshold)
        prevalence = self.positives / self.y.size
        return {
            "threshold": threshold,
            "model": (call.tp - odds * call.fp) / self.y.size,
            "all": prevalence - odds * (1 - prevalence),
            "none": 0.0,
        }

    def compare_reclassification(self, reference: ArrayLike) -> dict[str, float]:
        old = Endpoint.paired(self.y, reference)
        change = self.p - old.p
        pos = change[self.y == 1]
        neg = change[self.y == 0]
        if not len(pos) or not len(neg):
            raise ValueError("Reclassification requires both classes")
        gain = float(np.sign(pos).mean())
        reduction = float(-np.sign(neg).mean())
        return {
            "nri_events": gain,
            "nri_nonevents": reduction,
            "nri": gain + reduction,
            "idi": float(pos.mean() - neg.mean()),
        }


@dataclass(frozen=True)
class CalibrationBin:
    low: float
    high: float
    n: int
    score: float | None
    fraction: float | None


def ratio(num: int, den: int) -> float | None:
    return num / den if den else None


@dataclass(frozen=True)
class Confusion:
    tp: int
    fp: int
    tn: int
    fn: int

    def rates(self) -> dict[str, float | None]:
        return {
            "sensitivity": ratio(self.tp, self.tp + self.fn),
            "specificity": ratio(self.tn, self.tn + self.fp),
            "ppv": ratio(self.tp, self.tp + self.fp),
            "npv": ratio(self.tn, self.tn + self.fn),
        }

    def per_hundred(self) -> dict[str, float]:
        total = self.tp + self.fp + self.tn + self.fn
        if not total:
            raise ValueError("Empty threshold cohort")
        return {
            "correct_fibrosis": 100 * self.tp / total,
            "incorrect_fibrosis": 100 * self.fp / total,
            "viable_unflagged": 100 * self.tn / total,
            "fibrosis_unflagged": 100 * self.fn / total,
        }


def continual_summary(matrix: ArrayLike) -> dict[str, float]:
    scores = np.asarray(matrix, dtype=float)
    if scores.ndim != 2 or scores.shape[0] != scores.shape[1] or len(scores) < 2:
        raise ValueError("Expected accrual steps by sites")
    observed = scores[np.tril_indices(len(scores))]
    if not np.isfinite(observed).all() or np.any((observed < 0) | (observed > 1)):
        raise ValueError("Missing or invalid post-accrual score")
    final = scores[-1]
    forgetting = [max(0.0, float(scores[j:-1, j].max() - final[j])) for j in range(len(scores) - 1)]
    return {
        "average_auroc": float(final.mean()),
        "worst_auroc": float(final.min()),
        "backward_transfer_pp": 100 * float(np.mean(final[:-1] - scores.diagonal()[:-1])),
        "forgetting_pp": 100 * float(np.mean(forgetting)),
    }


def holm(pvalues: ArrayLike) -> FloatArray:
    values = probability(pvalues)
    order = np.argsort(values)
    result = np.empty_like(values)
    ranked = values[order] * np.arange(len(values), 0, -1)
    result[order] = np.minimum(1, np.maximum.accumulate(ranked))
    return result


def placements(endpoint: Endpoint) -> tuple[FloatArray, FloatArray]:
    positive = endpoint.p[endpoint.y == 1]
    negative = endpoint.p[endpoint.y == 0]
    if min(len(positive), len(negative)) < 2:
        raise ValueError("DeLong covariance requires two of each outcome")
    ordered_pos, ordered_neg = np.sort(positive), np.sort(negative)
    left_win = np.searchsorted(ordered_neg, positive, "left")
    right_win = np.searchsorted(ordered_neg, positive, "right")
    left_loss = np.searchsorted(ordered_pos, negative, "left")
    right_loss = np.searchsorted(ordered_pos, negative, "right")
    return (left_win + right_win) / (2 * negative.size), 1 - (left_loss + right_loss) / (
        2 * positive.size
    )


def delong(first: Endpoint, second: Endpoint) -> dict[str, float]:
    from scipy.special import ndtr

    if not np.array_equal(first.y, second.y):
        raise ValueError("Comparators must share the same lesion order")
    a1, b1 = placements(first)
    a2, b2 = placements(second)
    effect = float((a1 - a2).mean())
    variance = (a1 - a2).var(ddof=1) / len(a1) + (b1 - b2).var(ddof=1) / len(b1)
    se = float(np.sqrt(variance))
    p = float(2 * ndtr(-abs(effect / se))) if se else float(effect == 0)
    return {"difference": effect, "se": se, "p": p}


def quadratic_kappa(first: ArrayLike, second: ArrayLike, classes: int) -> float:
    a, b = vector(first), vector(second)
    levels = np.arange(classes)
    if a.shape != b.shape or classes < 2 or not np.isin(a, levels).all() or not np.isin(b, levels).all():
        raise ValueError("Invalid ordinal pairs")
    table = np.zeros((classes, classes))
    np.add.at(table, (a.astype(int), b.astype(int)), 1)
    loss = np.square(levels[:, None] - levels)
    expected = np.outer(table.sum(1), table.sum(0)) / len(a)
    denominator = np.sum(loss * expected)
    if not denominator:
        raise ValueError("Agreement undefined with a single common rating")
    return float(1 - np.sum(loss * table) / denominator)


def mixed_icc(ratings: ArrayLike) -> float:
    table = np.asarray(ratings, dtype=float)
    if table.ndim != 2 or min(table.shape) < 2 or not np.isfinite(table).all():
        raise ValueError("Expected complete subject-by-reader ratings")
    subjects, readers = table.shape
    grand = table.mean()
    means = table.mean(axis=1, keepdims=True)
    between = readers * np.square(means - grand).sum() / (subjects - 1)
    residual = table - means - table.mean(axis=0) + grand
    error = np.square(residual).sum() / ((subjects - 1) * (readers - 1))
    denominator = between + (readers - 1) * error
    if denominator == 0:
        raise ValueError("No between-subject or residual variation")
    return float((between - error) / denominator)
