from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
from pydicom import dcmread
from pydicom.dataset import FileDataset
from strata.archive import COLLECTIONS, Archive
from strata.dicom import Plane
from strata.diffusion import adc_factor


def read_mr_instance(path: Path) -> FileDataset:
    acquisition = (
        "SOPClassUID",
        "SOPInstanceUID",
        "StudyInstanceUID",
        "SeriesInstanceUID",
        "Modality",
        "ImageType",
        "RescaleSlope",
        "RescaleIntercept",
        "RescaleType",
    )
    encoding = (
        "Rows",
        "Columns",
        "SamplesPerPixel",
        "PhotometricInterpretation",
        "NumberOfFrames",
        "BitsAllocated",
        "BitsStored",
        "HighBit",
        "PixelRepresentation",
        "PixelData",
    )
    dataset = dcmread(path, specific_tags=[*acquisition, *encoding])
    if dataset.get("Modality") != "MR" or "PixelData" not in dataset:
        raise ValueError("Expected an MR image with stored pixels")
    sop_class = dataset.get("SOPClassUID")
    sop_instance = dataset.get("SOPInstanceUID")
    if not sop_class or sop_class != dataset.file_meta.get("MediaStorageSOPClassUID"):
        raise ValueError("Storage class differs between the image and file header")
    if not sop_instance or sop_instance != dataset.file_meta.get("MediaStorageSOPInstanceUID"):
        raise ValueError("Storage instance differs between the image and file header")
    return dataset


def series_coverage(archive: Archive, counts: Counter[str]) -> dict[str, int]:
    available = 0
    complete = 0
    studies = set()
    subjects = set()
    for uid, observations in counts.items():
        series = archive.series[uid]
        if observations > series.objects:
            raise ValueError("Read more distinct instances than the catalogue contains")
        available += series.objects
        complete += int(observations == series.objects)
        studies.add(series.study)
        subjects.add(series.patient)
    return {
        "subjects_read": len(subjects),
        "studies_read": len(studies),
        "series_read": len(counts),
        "complete_series_read": complete,
        "partial_series_read": len(counts) - complete,
        "catalogued_instances_in_selected_series": available,
        "unread_instances_in_selected_series": available - counts.total(),
    }


def file_hash(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def separate_query(index: Path, tables: dict[str, Path], source: str) -> tuple[int, ...]:
    if source == "acrin_6698":
        members = """SELECT a.dicom_patient_id FROM read_parquet(?) a
                     WHERE a.i_spy_2_research_id IN (SELECT patient_id FROM read_parquet(?))"""
        clinical = [tables[source], tables["ispy2"]]
    else:
        members = "SELECT dicom_patient_id FROM read_parquet(?)"
        clinical = [tables[source]]
    query = f"""SELECT count(distinct SeriesInstanceUID), count(distinct StudyInstanceUID),
                count(distinct PatientID) FROM read_parquet(?) WHERE collection_id=?
                AND analysis_result_id IS NULL AND PatientID IN ({members})"""
    with duckdb.connect() as db:
        result = db.execute(query, [str(index), source, *map(str, clinical)]).fetchone()
    if result is None:
        raise ValueError("Archive aggregate query returned no row")
    return tuple(map(int, result))


def pixel_checks(archive: Archive, source: str, files: list[Path]) -> dict[str, Any]:
    if not files:
        raise ValueError("Supply MR instances from every requested collection")
    shapes = set()
    encodings = set()
    roles = set()
    units = set()
    seen = set()
    counts: Counter[str] = Counter()
    for path in files:
        raw = read_mr_instance(path)
        item = archive.series.get(str(raw.SeriesInstanceUID))
        if item is None or item.study != str(raw.StudyInstanceUID) or item.collection != source:
            raise AssertionError("DICOM storage identity differs from source table")
        if raw.SOPInstanceUID in seen:
            raise ValueError("Repeated instance among verification inputs")
        seen.add(raw.SOPInstanceUID)
        counts[item.series] += 1
        array = Plane.inspect(path).signal()
        slope = float(raw.get("RescaleSlope", 1))
        offset = float(raw.get("RescaleIntercept", 0))
        expected = raw.pixel_array.astype(np.float64) * slope + offset
        if array.ndim != 2 or not np.array_equal(array, expected) or not np.isfinite(array).all():
            raise AssertionError("Reconstructed signal differs from native pixel representation")
        if item.role == "adc_map":
            factor = adc_factor(path)
            unit = str(raw.get("RescaleType", ""))
            if unit != "10^-3mm^2/s":
                raise ValueError("This independent ADC check requires the native ACRIN rescale unit")
            np.testing.assert_allclose(array * factor, expected / 1000, rtol=1e-12)
            units.add((unit, factor))
        shapes.add(array.shape)
        encodings.add(raw.file_meta.TransferSyntaxUID.name)
        roles.add(item.role)
    if source == "acrin_6698" and not units:
        raise ValueError("Include a native ACRIN ADC map to verify the physical unit conversion")
    return {
        "coverage": series_coverage(archive, counts),
        "instances": len(seen),
        "matrices": sorted(shapes),
        "indexed_image_roles": sorted(roles),
        "transfer_syntaxes": sorted(encodings),
        "adc_units_and_factors_to_mm2_s": sorted(units),
    }


def verify(index: Path, tables: dict[str, Path], samples: Path) -> dict[str, Any]:
    result = {}
    images = {}
    for cohort, sources in COLLECTIONS.items():
        archive = Archive.read(
            cohort, index, tables[sources[0]], tables.get("acrin_6698") if cohort == "P1" else None
        )
        summary = archive.summary()
        independent = tuple(
            map(sum, zip(*(separate_query(index, tables, src) for src in sources), strict=True))
        )
        if independent != (
            summary["source_series"],
            summary["studies"],
            summary["subjects_with_images"],
        ):
            raise AssertionError("Clinical membership and independent SQL aggregates differ")
        result[cohort] = {
            "read_from_original_tables": summary,
            "independent_sql_series_studies_subjects": independent,
        }
        if cohort == "P3":
            with duckdb.connect() as db:
                supported = db.execute(
                    """SELECT count(*) FROM read_parquet(?) WHERE mri_1='yes' AND
                       ((ac_only0_taxol1='0' AND mri_2='yes' AND mri_3='yes') OR
                        (ac_only0_taxol1='1' AND mri_4='yes' AND (mri_2='yes' OR mri_3='yes')))""",
                    [str(tables[sources[0]])],
                ).fetchone()
            if supported is None or supported[0] != summary["subjects_with_all_three_protocol_roles"]:
                raise AssertionError("Imaging chronology and clinical scan availability disagree")
            result[cohort]["independent_clinical_three_stage_subjects"] = supported[0]
        for source in sources:
            images[source] = pixel_checks(archive, source, sorted((samples / source).rglob("*.dcm")))
    return {
        "source_sha256": {
            name: file_hash(path) for name, path in {"idc_index": index, **tables}.items()
        },
        "cohort_linkage": result,
        "real_pixel_decode": images,
    }


def main() -> None:
    cli = argparse.ArgumentParser(
        description="Verify IDC cohort linkage and independent DICOM rescaling"
    )
    cli.add_argument("index", type=Path)
    cli.add_argument("samples", type=Path)
    for source in (s for group in COLLECTIONS.values() for s in group):
        cli.add_argument("--" + source.replace("_", "-"), dest=source, type=Path, required=True)
    args = cli.parse_args()
    tables = {source: getattr(args, source) for group in COLLECTIONS.values() for source in group}
    json.dump(verify(args.index, tables, args.samples), sys.stdout, indent=2, allow_nan=False)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
