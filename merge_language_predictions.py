#!/usr/bin/env python
"""Merge per-language MultiLexNorm final JSON files and recompute metrics."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", default="/content/drive/MyDrive/인지개과제")
    parser.add_argument("--langs", required=True, help="Comma-separated languages, e.g. en,hr,de,nl")
    parser.add_argument("--pattern", default="final_{lang}_byt5_synth.json")
    parser.add_argument("--fallback_pattern", default=None)
    parser.add_argument("--output", default="/content/drive/MyDrive/인지개과제/combined_result.json")
    return parser.parse_args()


def import_evaluate() -> Optional[Callable]:
    try:
        if "/content" not in sys.path:
            sys.path.append("/content")
        from utils import evaluate

        print("Using evaluate from utils.py.")
        return evaluate
    except Exception as exc:
        print(f"utils.evaluate unavailable ({exc}). Using compatible fallback.")
        return None


def row_to_tokens(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [str(x) for x in value]
    if isinstance(value, str):
        return value.strip().split()
    return str(value).strip().split()


def flatten(values: Sequence[Any]) -> List[str]:
    tokens: List[str] = []
    for value in values:
        tokens.extend(row_to_tokens(value))
    return tokens


def fallback_evaluate(raw: Sequence[Any], norm: Sequence[Any], pred: Sequence[Any]) -> Tuple[float, float, float]:
    raw_flat = flatten(raw)
    norm_flat = flatten(norm)
    pred_flat = flatten(pred)
    n = min(len(raw_flat), len(norm_flat), len(pred_flat))
    if n == 0:
        return 0.0, 0.0, 0.0
    lai_acc = sum(r == nrm for r, nrm in zip(raw_flat[:n], norm_flat[:n])) / n
    accuracy = sum(p == nrm for p, nrm in zip(pred_flat[:n], norm_flat[:n])) / n
    err = 0.0 if lai_acc == 1.0 else (accuracy - lai_acc) / (1.0 - lai_acc)
    print(f"Baseline acc.(LAI): {lai_acc * 100:.2f}")
    print(f"Accuracy:           {accuracy * 100:.2f}")
    print(f"ERR:                {err * 100:.2f}")
    return lai_acc, accuracy, err


def safe_evaluate(evaluate_fn: Optional[Callable], raw: Sequence[Any], norm: Sequence[Any], pred: Sequence[Any]) -> Tuple[float, float, float]:
    if evaluate_fn is not None:
        try:
            return evaluate_fn(raw, norm, pred)
        except Exception as exc:
            print(f"utils.evaluate failed ({exc}); using fallback.")
    return fallback_evaluate(raw, norm, pred)


def resolve_file(input_dir: Path, lang: str, pattern: str, fallback_pattern: Optional[str]) -> Path:
    primary = input_dir / pattern.format(lang=lang)
    if primary.exists():
        return primary
    if fallback_pattern:
        fallback = input_dir / fallback_pattern.format(lang=lang)
        if fallback.exists():
            print(f"{lang}: synth file missing; using fallback {fallback.name}")
            return fallback
    raise FileNotFoundError(f"No prediction file found for {lang}: tried {primary.name}" + (f" and {fallback_pattern.format(lang=lang)}" if fallback_pattern else ""))


def main() -> None:
    args = parse_args()
    evaluate_fn = import_evaluate()
    input_dir = Path(args.input_dir)
    langs = [lang.strip() for lang in args.langs.split(",") if lang.strip()]
    if not langs:
        raise ValueError("--langs must contain at least one language code")

    all_raw: List[Any] = []
    all_norm: List[Any] = []
    all_pred: List[Any] = []
    per_language: Dict[str, Dict[str, Any]] = {}
    used_files: Dict[str, str] = {}

    for lang in langs:
        path = resolve_file(input_dir, lang, args.pattern, args.fallback_pattern)
        with path.open("r", encoding="utf-8") as f:
            result = json.load(f)
        raw = result.get("raw", [])
        norm = result.get("norm", [])
        pred = result.get("pred", [])
        if not (len(raw) == len(norm) == len(pred)):
            raise ValueError(f"{path} has misaligned raw/norm/pred lengths: {len(raw)}, {len(norm)}, {len(pred)}")
        lai_acc, accuracy, err = safe_evaluate(evaluate_fn, raw, norm, pred)
        per_language[lang] = {
            "file": str(path),
            "rows": len(raw),
            "lai_accuracy": lai_acc,
            "accuracy": accuracy,
            "err": err,
            "Accuracy": accuracy * 100,
            "ERR": err * 100,
        }
        used_files[lang] = str(path)
        all_raw.extend(raw)
        all_norm.extend(norm)
        all_pred.extend(pred)
        print(f"{lang}: loaded {len(raw)} rows from {path.name}; ERR={err * 100:.2f}, Accuracy={accuracy * 100:.2f}")

    print("\n=== Overall ===")
    lai_acc, accuracy, err = safe_evaluate(evaluate_fn, all_raw, all_norm, all_pred)
    combined = {
        "raw": all_raw,
        "norm": all_norm,
        "pred": all_pred,
        "ERR": err * 100,
        "Accuracy": accuracy * 100,
        "languages": langs,
        "metrics": {
            "lai_accuracy": lai_acc,
            "accuracy": accuracy,
            "err": err,
            "per_language": per_language,
            "files": used_files,
        },
    }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as f:
        json.dump(combined, f, ensure_ascii=False, indent=2)
    print(f"Saved combined result to {output}")


if __name__ == "__main__":
    main()
