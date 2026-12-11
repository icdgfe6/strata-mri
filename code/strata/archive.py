from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import numpy as np

from .clinical import table_rows
from .preparation import emit_csv, prepare_rows, relative_file
from .records import ACQUISITION

COLLECTIONS = {
    "P1": ("ispy2", "acrin_6698"),
    "P2": ("duke_breast_cancer_mri",),
    "P3": ("breast_mri_nact_pilot",),
}
PATIENT_FIELDS = {
    "ispy2": ("patient_id", "pcr"),
    "acrin_6698": ("i_spy_2_research_id", "pcr"),
    "duke_breast_cancer_mri": (
        "patient_information_patient_id",
        "tumor_response_pathologic_response_to_neoadjuvant_therapy_",
    ),
    "breast_mri_nact_pilot": ("patient_id", "clinical_response"),
}


@dataclass(frozen=True)
class StudySeries:
    collection: str
    patient: str
    study: str
    series: str
    visit: str
    role: str
    description: str
    objects: int
    location: str
    protocol_role: str = ""


def pilot_schedule(
    database: duckdb.DuckDBPyConnection, index: Path, clinical: Path
) -> dict[str, tuple[str, str]]:
    sql = """SELECT PatientID, StudyInstanceUID, min(StudyDate), count(distinct StudyDate)
             FROM read_parquet(?) WHERE collection_id='breast_mri_nact_pilot' AND analysis_result_id IS NULL
             GROUP BY PatientID, StudyInstanceUID ORDER BY PatientID, min(StudyDate)"""
    dated: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for patient, study, day, distinct_days in database.execute(sql, [str(index)]).fetchall():
        dated[patient].append((study, str(day) if day and distinct_days == 1 else ""))
    result = {}
    sql = """SELECT dicom_patient_id, ac_only0_taxol1, mri_1, mri_2, mri_3, mri_4 FROM read_parquet(?)"""
    for patient, taxane, *flags in database.execute(sql, [str(clinical)]).fetchall():
        studies = dated.get(patient, [])
        dates = {day for _, day in studies}
        flag_values = [str(x or "").strip().lower() for x in flags]
        if set(flag_values) - {"", "yes"} or "" in dates or len(dates) != len(studies):
            continue
        exams = [k for k, flag in enumerate(flag_values, 1) if flag == "yes"]
        if len(exams) != len(studies):
            continue
        third = ""
        if str(taxane) == "0":
            third = "presurgery"
        elif str(taxane) == "1" and 4 in exams:
            third = "interim"
        roles = {1: "baseline", 2: "interim", 3: third, 4: "presurgery"}
        for (study, _), exam in zip(studies, exams, strict=True):
            result[study] = f"MRI_{exam}", roles[exam]
    return result


def image_role(collection: str, modality: str, description: str) -> str:
    name = description.casefold()
    if modality == "SEG" or any(term in name for term in ("segmentation", "analysis mask", "dwi mask")):
        return "segmentation"
    if modality != "MR":
        return "other"
    if re.search(r"\badc\b", name):
        return "adc_map"
    if re.search(r"\b(ser|pe\d+|mip|subtraction|sub)\b", name):
        return "derived_map"
    if "uni-lateral cropped" in name:
        return "cropped_mr"
    if re.search(r"\b(dwi|diffusion|trace|localizer|locator|scout)\b", name):
        return "non_dce"
    if collection == "duke_breast_cancer_mri" and re.search(r"\bdyn(?:amic)?\b|\bpass\b", name):
        return "dce_candidate"
    if any(
        term in name
        for term in ("dynamic", "original dce", "dynviews", "dynaviews", "dyn ", "vibe post", "vibe pre")
    ):
        return "dce_candidate"
    return "review_mr"


def clinical_members(
    paths: dict[str, Path], cohort: str
) -> tuple[dict[tuple[str, str], str], dict[str, Any]]:
    members: dict[tuple[str, str], str] = {}
    availability: dict[str, Any] = {}
    ispy_ids: set[str] = set()
    with duckdb.connect() as database:
        for collection in COLLECTIONS[cohort]:
            key, outcome = PATIENT_FIELDS[collection]
            query = f'SELECT dicom_patient_id, "{key}", "{outcome}" FROM read_parquet(?)'
            rows = database.execute(query, [str(paths[collection])]).fetchall()
            dicom_ids: set[str] = set()
            research_ids: set[str] = set()
            available = 0
            for series_id, research_id, response in rows:
                if series_id is None or research_id is None:
                    raise ValueError("A clinical source row has no participant linkage")
                patient, research = str(series_id).strip(), str(research_id).strip()
                if not patient or not research or patient in dicom_ids or research in research_ids:
                    raise ValueError("Ambiguous participant linkage in clinical source")
                dicom_ids.add(patient)
                research_ids.add(research)
                if collection == "acrin_6698" and research not in ispy_ids:
                    continue
                canonical = research if cohort == "P1" else patient
                members[collection, patient] = canonical
                if response is not None and str(response).strip().lower() not in ("", "na", "n/a"):
                    available += 1
            if collection == "ispy2":
                ispy_ids = research_ids
            availability[collection] = {
                "source_rows": len(rows),
                "linked_clinical_rows": sum(k[0] == collection for k in members),
                "native_outcome_column": outcome,
                "linked_rows_with_native_outcome": available,
            }
    return members, availability


@dataclass
class Archive:
    cohort: str
    series: dict[str, StudySeries]
    clinical: dict[str, Any]
    enrolled: int
    manifest_entries: int | None

    @classmethod
    def read(
        cls,
        cohort: str,
        index: Path,
        clinical: Path,
        diffusion_clinical: Path | None,
        series_manifest: Path | None = None,
    ) -> Archive:
        sources = COLLECTIONS[cohort]
        paths = {sources[0]: clinical}
        if cohort == "P1":
            if diffusion_clinical is None:
                raise ValueError("P1 requires the ACRIN clinical crosswalk")
            paths[sources[1]] = diffusion_clinical
        elif diffusion_clinical is not None:
            raise ValueError("The ACRIN crosswalk belongs to P1")
        members, coverage = clinical_members(paths, cohort)
        permitted = None if series_manifest is None else manifest_series(series_manifest)
        by_series = {}
        ownership: dict[str, str] = {}
        sql = """SELECT collection_id, PatientID, StudyInstanceUID, SeriesInstanceUID, StudyDescription,
                        SeriesDescription, Modality, instanceCount, series_aws_url
                 FROM read_parquet(?) WHERE collection_id IN (SELECT unnest(?))
                 AND analysis_result_id IS NULL"""
        with duckdb.connect() as db:
            pilot = pilot_schedule(db, index, clinical) if cohort == "P3" else {}
            for source, key, study, series, title, description, modality, count, location in db.execute(
                sql, [str(index), list(sources)]
            ).fetchall():
                patient = members.get((source, key))
                if patient is None or permitted is not None and series not in permitted:
                    continue
                if (
                    not study
                    or not series
                    or series in by_series
                    or ownership.setdefault(study, patient) != patient
                ):
                    raise ValueError("Inconsistent study or series identity in archive")
                visit, role = pilot.get(study, ("", ""))
                if cohort == "P1":
                    match = re.search(
                        r"\bMRI[_ -](T[0-3])\b", (title or "").replace("_MRI", " MRI"), re.I
                    )
                    if match:
                        visit = match.group(1).upper()
                by_series[series] = StudySeries(
                    source,
                    patient,
                    study,
                    series,
                    visit,
                    image_role(source, modality, description or ""),
                    description or "",
                    int(count),
                    location or "",
                    role,
                )
        if not by_series:
            raise ValueError("Clinical participants did not match any source imaging series")
        return cls(
            cohort,
            by_series,
            coverage,
            len(set(members.values())),
            None if permitted is None else len(permitted),
        )

    def summary(self) -> dict[str, Any]:
        visits: dict[str, set[str]] = defaultdict(set)
        studies: dict[str, set[str]] = defaultdict(set)
        patients: dict[str, set[str]] = defaultdict(set)
        categories: Counter[str] = Counter()
        stages: dict[str, set[str]] = defaultdict(set)
        for item in self.series.values():
            studies[item.patient].add(item.study)
            visits[item.patient].add(item.visit)
            patients[item.collection].add(item.patient)
            categories[item.role] += 1
            if item.protocol_role:
                stages[item.patient].add(item.protocol_role)
        result: dict[str, Any] = {
            "cohort": self.cohort,
            "enrolled_subjects": self.enrolled,
            "subjects_with_images": len(studies),
            "studies": sum(map(len, studies.values())),
            "source_series": len(self.series),
            "subjects_by_collection": {k: len(v) for k, v in patients.items()},
            "studies_per_subject_histogram": dict(sorted(Counter(map(len, studies.values())).items())),
            "subjects_with_at_least_three_studies": sum(len(s) >= 3 for s in studies.values()),
            "series_roles": dict(sorted(categories.items())),
            "clinical_fields": self.clinical,
        }
        result["manifest_entries"] = self.manifest_entries
        result["selection"] = (
            "series_manifest_intersection"
            if self.manifest_entries is not None
            else "clinical_membership"
        )
        if self.manifest_entries is not None:
            result["manifest_series_outside_clinical_index_intersection"] = self.manifest_entries - len(
                self.series
            )
        if self.cohort == "P1":
            result["subjects_with_baseline_interim_presurgery_tags"] = sum(
                "T0" in v and "T3" in v and bool(v & {"T1", "T2"}) for v in visits.values()
            )
        if self.cohort == "P3":
            result["subjects_with_all_three_protocol_roles"] = sum(
                roles >= {"baseline", "interim", "presurgery"} for roles in stages.values()
            )
            result["studies_with_matched_native_exam"] = len(
                {s.study for s in self.series.values() if s.visit}
            )
        return result

    def inventory(self, path: Path) -> None:
        columns = (
            "collection",
            "patient",
            "study_uid",
            "series_uid",
            "archive_visit",
            "protocol_role",
            "role",
            "series_description",
            "instances",
            "series_location",
        )
        rows = [
            dict(
                zip(
                    columns,
                    (
                        s.collection,
                        s.patient,
                        s.study,
                        s.series,
                        s.visit,
                        s.protocol_role,
                        s.role,
                        s.description,
                        str(s.objects),
                        s.location,
                    ),
                    strict=True,
                )
            )
            for s in sorted(self.series.values(), key=lambda x: (x.patient, x.study, x.series))
        ]
        emit_csv(path, columns, rows)

    def prepare(self, visits: Path, pathology: Path, destination: Path) -> dict[str, Any]:
        if (destination / f"{self.cohort}.test.csv").exists():
            raise FileExistsError("External partition already present")
        rows = table_rows(
            visits, {"patient", "lesion", "series_uid", "visit", "week", "scan", *ACQUISITION}
        )
        labels = {}
        for row in table_rows(
            pathology, {"patient", "lesion", "specimen_reference", "fibrosis_only"}, allow_empty=True
        ):
            key = row["patient"], row["lesion"]
            if (
                not all(key)
                or key in labels
                or not row["specimen_reference"].strip()
                or row["fibrosis_only"] not in ("0", "1")
            ):
                raise ValueError("Each lesion requires one reviewed binary specimen label")
            labels[key] = row["fibrosis_only"]
        linked = []
        unlabelled: set[tuple[str, str]] = set()
        used: dict[tuple[str, str], dict[str, str]] = defaultdict(dict)
        for row in rows:
            key = row["patient"], row["lesion"]
            item = self.series.get(row["series_uid"])
            if item is None or item.patient != key[0] or not key[1].strip():
                raise ValueError("Clinical participant, selected image and specimen linkage must agree")
            if key not in labels:
                unlabelled.add(key)
                continue
            if item.role not in ("dce_candidate", "review_mr"):
                raise ValueError("Expected a reviewed original DCE acquisition")
            visit = row["visit"]
            if visit not in ("0", "1", "2") or visit in used[key] or item.study in used[key].values():
                raise ValueError("Treatment visits must refer to distinct studies and distinct roles")
            if self.cohort == "P1" and item.visit not in (
                {"0": {"T0"}, "1": {"T1", "T2"}, "2": {"T3"}}[visit]
            ):
                raise ValueError("I-SPY2 study time point conflicts with the treatment visit")
            if (
                item.protocol_role
                and item.protocol_role != ("baseline", "interim", "presurgery")[int(visit)]
            ):
                raise ValueError("Reviewed treatment visit conflicts with the pilot clinical schedule")
            with np.load(relative_file(visits.parent, row["scan"]), allow_pickle=False) as bundle:
                if not {"source_series_uids", "source_study_uid"}.issubset(bundle.files):
                    raise ValueError("Archive visit requires a study-linked DICOM bundle")
                included = tuple(bundle["source_series_uids"].tolist())
                if str(bundle["source_study_uid"].item()) != item.study or item.series not in included:
                    raise ValueError("Visit bundle does not contain the selected source series")
                for uid in included:
                    other = self.series.get(uid)
                    if (
                        other is None
                        or other.study != item.study
                        or other.patient != item.patient
                        or other.role not in ("dce_candidate", "review_mr")
                    ):
                        raise ValueError("Incompatible series mixed in visit bundle")
                if ("adc" in bundle) != ("source_adc_uid" in bundle):
                    raise ValueError("An external ADC measurement requires its source ADC series")
                if "source_adc_uid" in bundle:
                    adc_series = self.series.get(str(bundle["source_adc_uid"].item()))
                    if (
                        adc_series is None
                        or adc_series.study != item.study
                        or adc_series.patient != item.patient
                        or adc_series.role != "adc_map"
                    ):
                        raise ValueError("Diffusion series does not belong to this reviewed study")
            used[key][visit] = item.study
            linked.append({**row, "site": self.cohort, "split": "test", "fibrosis_only": labels[key]})
        eligible = {key for key, roles in used.items() if set(roles) == {"0", "1", "2"}}
        complete = [r for r in linked if (r["patient"], r["lesion"]) in eligible]
        report: dict[str, Any] = {
            "cohort": self.cohort,
            "reviewed_lesions": len(used) + len(unlabelled),
            "missing_specimen_label": len(unlabelled),
            "incomplete_trajectory": len(used) - len(eligible),
            "three_linked_visits_and_pathology": len(eligible),
        }
        if complete:
            report.update(prepare_rows(complete, visits.parent, destination, self.cohort))
            excluded = report["analysis_exclusions"].get("incomplete_adc_lesions", 0)
            report["complete_case_lesions"] = len(eligible) - excluded
        else:
            report["complete_case_lesions"] = 0
        return report


def manifest_series(path: Path) -> set[str]:
    found = False
    uids = set()
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not found:
            found = line == "ListOfSeriesToDownload="
        elif line:
            if not re.fullmatch(r"[0-9]+(?:\.[0-9]+)+", line):
                raise ValueError("Invalid series UID in NBIA manifest")
            uids.add(line)
    if not uids:
        raise ValueError("Empty or unrecognized NBIA series manifest")
    return uids
