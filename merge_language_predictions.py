"""Merge language-specific MultiLexNorm prediction files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from utils import zip_files_flat


REQUIRED_KEYS = {"raw", "lang", "pred"}


def load_prediction_file(path):
    with Path(path).open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"{path} must contain a JSON list of records.")
    return data


def validate_record(record, source):
    missing = REQUIRED_KEYS - set(record)
    if missing:
        raise ValueError(f"{source} has a record missing keys: {sorted(missing)}")
    if not isinstance(record["raw"], list):
        raise ValueError(f"{source} has a record where raw is not a list.")
    if not isinstance(record["pred"], list):
        raise ValueError(f"{source} has a record where pred is not a list.")
    if len(record["raw"]) != len(record["pred"]):
        raise ValueError(f"{source} has a record where raw and pred lengths differ.")
    if "norm" in record and isinstance(record["norm"], list) and len(record["norm"]) not in {0, len(record["raw"])}:
        raise ValueError(f"{source} has a record where norm length does not match raw length.")
    if not isinstance(record["lang"], str):
        raise ValueError(f"{source} has a record where lang is not a string.")


def dedupe_key(record):
    norm = record.get("norm")
    return (
        record.get("lang"),
        json.dumps(record.get("raw"), ensure_ascii=False, separators=(",", ":")),
        json.dumps(norm, ensure_ascii=False, separators=(",", ":")) if norm is not None else "",
    )


def merge_predictions(paths):
    merged = []
    seen = {}
    duplicates = 0
    for path in paths:
        records = load_prediction_file(path)
        for record in records:
            validate_record(record, path)
            key = dedupe_key(record)
            if key in seen:
                duplicates += 1
                merged[seen[key]] = record
            else:
                seen[key] = len(merged)
                merged.append(record)
    return merged, duplicates


def parse_args():
    parser = argparse.ArgumentParser(description="Merge per-language predictions.json files.")
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--zip", action="store_true", help="Create a submission zip next to output-dir.")
    parser.add_argument("--no-zip", action="store_true", help="Do not create a zip, even if --zip is set.")
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    merged, duplicates = merge_predictions(args.inputs)
    pred_path = output_dir / "predictions.json"
    summary_path = output_dir / "merge_summary.json"

    pred_path.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {
        "inputs": args.inputs,
        "num_records": len(merged),
        "duplicates_replaced": duplicates,
        "languages": sorted(pd.Series([record["lang"] for record in merged]).unique().tolist()) if merged else [],
        "output_path": str(pred_path),
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.zip and not args.no_zip:
        zip_files_flat(str(output_dir), f"{output_dir}.zip", flag="-j")

    print(f"Wrote merged predictions: {pred_path}")
    print(f"Wrote merge summary: {summary_path}")


if __name__ == "__main__":
    main()
