from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .accrual import train_sequence
from .alignment import track_mask
from .assessment import assess_boundaries
from .benchmark import ComparatorStudy
from .clinical import adjudication, pathology_join, pathology_transfer, reader_study, stratified
from .contrasts import Arm, collect_scores
from .dicom import assemble_phases
from .document_audit import document_report
from .experiment import (
    RadiomicMatrix,
    benchmark_sequence,
    development_search,
    kinetic_benchmark,
    volume_study,
)
from .matrix_assay import assay_summary
from .mechanism import gate_analysis
from .paired_tables import ScoreTable
from .preparation import check_accrual, prepare_visits
from .replicas import group, rank_count
from .settings import Schedule
from .surveillance import window_report
from .transport import compare_perturbations, out_of_site


def parser() -> argparse.ArgumentParser:
    program = argparse.ArgumentParser(
        prog="strata", description="Site-sequential training and retrospective cohort analysis"
    )
    operations = program.add_subparsers(dest="operation", required=True)
    training = {}
    for name in ("train", "benchmark", "search", "kinetic", "volumes", "assess"):
        action = operations.add_parser(name)
        training[name] = action
        action.add_argument("data", type=Path)
        action.add_argument("--schedule", type=Path, default=Path("design/accrual.yaml"))
        action.add_argument("--set", action="append", default=[], metavar="FIELD=VALUE")
        action.add_argument("--device", default="cpu")
    fit = training["train"]
    fit.add_argument("directory", type=Path)
    fit.add_argument("--resume", type=Path)
    fit.add_argument(
        "--ablation",
        choices=(
            "full",
            "trajectory",
            "guard",
            "trajectory_guard",
            "fixed_step",
            "single_state",
            "uniform_fisher",
            "acquisition",
        ),
        default="full",
    )
    training["assess"].add_argument("directory", type=Path)
    training["benchmark"].add_argument("method", choices=ComparatorStudy.methods)
    training["search"].add_argument("dimension")
    training["search"].add_argument("choices", nargs="*")
    training["volumes"].add_argument("destination", type=Path)
    training["volumes"].add_argument("--channels", type=int, choices=(1, 3), required=True)
    prepare = operations.add_parser("prepare")
    prepare.add_argument("manifest", type=Path)
    prepare.add_argument("directory", type=Path)
    schema = operations.add_parser("cohort")
    schema.add_argument("directory", type=Path)
    schema.add_argument("--sites", default="ABCDEF")
    tracking = operations.add_parser("track")
    tracking.add_argument("baseline", type=Path)
    tracking.add_argument("followup", type=Path)
    tracking.add_argument("destination", type=Path)
    tracking.add_argument("--correction", type=Path)
    tracking.add_argument("--transform", type=Path)
    for name in ("paper", "assay", "adjudication", "readers", "windows", "radiomics", "scores"):
        analysis = operations.add_parser(name)
        analysis.add_argument("table", type=Path)
        if name == "paper":
            analysis.add_argument("--schedule", type=Path, default=Path("design/accrual.yaml"))
        if name in ("readers", "scores", "radiomics"):
            analysis.add_argument("--seed", type=int, default=37)
            analysis.add_argument("--repeats", type=int, default=100 if name == "radiomics" else 2000)
        if name == "windows":
            analysis.add_argument("development_scores", type=Path)
        if name == "scores":
            analysis.add_argument("target")
            analysis.add_argument("--compare", nargs="+")
            analysis.add_argument("--factorial", nargs=3, metavar=("NO_STATE", "NO_GUARD", "NEITHER"))
            analysis.add_argument("--report-column")
            analysis.add_argument("--pathology", type=Path)
            analysis.add_argument("--rcb-cuts", type=float, nargs=3)
    slices = operations.add_parser("dicom")
    slices.add_argument("manifest", type=Path)
    slices.add_argument("regions", type=Path)
    slices.add_argument("output", type=Path)
    slices.add_argument("--diffusion", type=Path)
    outside = operations.add_parser("transfer")
    outside.add_argument("root", type=Path)
    outside.add_argument("boundary", type=Path)
    outside.add_argument("table", type=Path)
    outside.add_argument("target_site")
    outside.add_argument("source_site")
    outside.add_argument("--device", default="cpu")
    stress = operations.add_parser("perturbations")
    stress.add_argument("table", type=Path)
    for arm in (outside, stress):
        arm.add_argument("--seed", default=37, type=int)
        arm.add_argument("--repeats", default=2000, type=int)
    audit = operations.add_parser("mechanism")
    audit.add_argument("data", type=Path)
    audit.add_argument("boundary", type=Path)
    audit.add_argument("site")
    audit.add_argument("--reference-weeks", required=True, type=float)
    audit.add_argument("--unit-groups", type=Path)
    audit.add_argument("--later", type=Path)
    audit.add_argument("--device", default="cpu")
    audit.add_argument("--seed", type=int, default=37)
    paired = operations.add_parser("pair")
    paired.add_argument("data", type=Path)
    paired.add_argument("destination", type=Path)
    paired.add_argument("--arm", type=Arm.parse, action="append", required=True)
    paired.add_argument("--documented", type=Path)
    paired.add_argument("--sites", default="ABCDEF")
    paired.add_argument("--device", default="cpu")
    for operation in ("archive-index", "archive-prepare"):
        reader = operations.add_parser(operation)
        reader.add_argument("cohort", choices=("P1", "P2", "P3"))
        reader.add_argument("index", type=Path)
        reader.add_argument("clinical", type=Path)
        reader.add_argument("--acrin-clinical", type=Path)
        reader.add_argument("--series-manifest", type=Path)
        if operation == "archive-index":
            reader.add_argument("--inventory", type=Path)
        else:
            reader.add_argument("visits", type=Path)
            reader.add_argument("pathology", type=Path)
            reader.add_argument("destination", type=Path)
    native = operations.add_parser("archive-dicom")
    native.add_argument("directory", type=Path)
    native.add_argument("phases", type=Path)
    native.add_argument("regions", type=Path)
    native.add_argument("output", type=Path)
    adc = native.add_mutually_exclusive_group()
    adc.add_argument("--diffusion", type=Path)
    adc.add_argument("--adc-series")
    native.add_argument("--fixed-to-adc", type=Path)
    return program


def score_analysis(args: argparse.Namespace) -> dict[str, Any]:
    table = ScoreTable.read(args.table)
    result = table.operating_points(args.target)
    if args.compare:
        result["paired"] = table.discrimination(args.target, args.compare, args.repeats, args.seed)
    if args.factorial:
        a, b, c = args.factorial
        result["factorial"] = table.factorial(args.target, a, b, c, args.repeats, args.seed)
    if args.report_column:
        result["utility"] = table.decision_analysis(
            args.target, args.report_column, args.repeats, args.seed
        )
    if args.rcb_cuts and not args.pathology:
        raise ValueError("RCB cutpoints require linked pathology")
    if args.pathology:
        descriptors = pathology_join(args.pathology, table)
        data = table.endpoint(args.target)
        result["strata"] = stratified(data, descriptors, args.repeats, args.seed)
        if args.rcb_cuts:
            a, b, c = args.rcb_cuts
            result["pathology"] = pathology_transfer(data, descriptors, (a, b, c))
    return result


def execute(args: argparse.Namespace) -> dict[str, Any]:
    operation = args.operation
    if operation == "archive-dicom":
        from .archive_phases import read_acquisition

        return read_acquisition(
            args.directory,
            args.phases,
            args.regions,
            args.output,
            args.diffusion,
            args.adc_series,
            args.fixed_to_adc,
        )
    if operation in ("archive-index", "archive-prepare"):
        from .archive import Archive

        archive = Archive.read(
            args.cohort, args.index, args.clinical, args.acrin_clinical, args.series_manifest
        )
        if operation == "archive-prepare":
            return archive.prepare(args.visits, args.pathology, args.destination)
        if args.inventory is not None:
            archive.inventory(args.inventory)
        return archive.summary()
    if operation == "mechanism":
        return gate_analysis(
            args.data,
            args.boundary,
            args.site,
            torch.device(args.device),
            args.reference_weeks,
            args.unit_groups,
            args.later,
            args.seed,
        )
    if operation == "pair":
        return collect_scores(
            args.data, args.arm, args.sites, args.destination, torch.device(args.device), args.documented
        )
    if operation == "dicom":
        return assemble_phases(args.manifest, args.regions, args.output, args.diffusion)
    if operation == "transfer":
        return out_of_site(
            args.root,
            args.boundary,
            args.table,
            args.target_site,
            args.source_site,
            torch.device(args.device),
            args.repeats,
            args.seed,
        )
    if operation == "perturbations":
        return compare_perturbations(args.table, args.repeats, args.seed)
    if operation == "scores":
        return score_analysis(args)
    if operation == "paper":
        return document_report(args.table, args.schedule)
    if operation == "readers":
        return reader_study(args.table, args.repeats, args.seed)
    if operation == "windows":
        return window_report(args.table, np.loadtxt(args.development_scores, ndmin=1))
    if operation == "assay":
        return assay_summary(args.table)
    if operation == "adjudication":
        return adjudication(args.table)
    if operation == "radiomics":
        return RadiomicMatrix.read(args.table).experiment(args.seed, args.repeats)
    if operation == "prepare":
        return prepare_visits(args.manifest, args.directory)
    if operation == "cohort":
        return check_accrual(args.directory, args.sites)
    if operation == "track":
        track_mask(args.baseline, args.followup, args.destination, args.correction, args.transform)
        return {"mask_written": True}
    cfg = Schedule.read(args.schedule, args.set)
    device = torch.device(args.device)
    if operation == "train":
        with group(device) as worker_device:
            history = train_sequence(
                args.data, args.directory, cfg.ablate(args.ablation), worker_device, args.resume
            )
            if rank_count()[0] != 0:
                return {}
        return {"accrual": history}
    if operation == "assess":
        return assess_boundaries(args.data, args.directory, cfg.sites, device)
    if operation == "benchmark":
        return benchmark_sequence(args.data, cfg, args.method, device)
    if operation == "kinetic":
        return kinetic_benchmark(args.data, cfg)
    if operation == "volumes":
        return volume_study(args.data, args.destination, args.channels, cfg, device)
    if operation == "search":
        if not args.choices:
            with (args.schedule.parent / "sensitivity.json").open() as source:
                args.choices = json.load(source)["grid"][args.dimension]
        field = getattr(cfg, args.dimension)
        if type(field) not in (float, int):
            raise ValueError("Search requires a numeric setting")
        return development_search(
            args.data, cfg, args.dimension, [type(field)(v) for v in args.choices], device
        )
    raise ValueError("Unknown study operation")


def main() -> None:
    result = execute(parser().parse_args())
    if not result:
        return
    logging.basicConfig(format="%(message)s", level=logging.INFO)
    logging.getLogger("strata").info(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
