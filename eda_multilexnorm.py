#!/usr/bin/env python
"""Language-wise EDA for MultiLexNorm2026.

The script builds token-level data from sentence-level train/dev/test files,
computes language and script statistics, evaluates an MFR baseline, saves
report-ready figures, and writes a Korean summary for the modeling motivation.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


LATIN_LANGS = {"en", "de", "da", "es", "hr", "id", "id-en", "it", "nl", "sl", "sr", "tr", "tr-de", "vi"}
NON_LATIN_LANGS = {"ko", "ja", "th"}
FILE_EXTENSIONS = {".json", ".jsonl", ".csv"}
SPLIT_RE = re.compile(r"(?:^|[_\-.\\/])(train|dev|valid|validation|test)(?:[_\-.\\/]|$)", re.IGNORECASE)
PUNCT_RE = re.compile(r"[\W_]+", re.UNICODE)
APOSTROPHES = {"'", "`", "’", "‘", "ʼ", "＇"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="./data", help="Directory that contains train/dev/test data files.")
    parser.add_argument("--output-dir", default="./results/eda", help="Directory for EDA tables and figures.")
    parser.add_argument("--repo-root", default=".", help="Repository root used as a fallback data search location.")
    parser.add_argument("--max-examples-per-lang", type=int, default=20)
    return parser.parse_args()


def log(message: str) -> None:
    print(f"[EDA] {message}", flush=True)


def ensure_output_dirs(output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    return figures_dir


def infer_split(path: Path) -> Optional[str]:
    match = SPLIT_RE.search(str(path).replace("\\", "/"))
    if not match:
        return None
    split = match.group(1).lower()
    if split in {"valid", "validation"}:
        return "dev"
    return split


def find_data_files(data_root: Path, repo_root: Path, output_dir: Path) -> List[Tuple[Optional[str], Path]]:
    """Find likely train/dev/test files without assuming a fixed directory layout."""
    search_roots: List[Path] = []
    if data_root.exists():
        search_roots.append(data_root)
    if repo_root.exists() and repo_root.resolve() not in {p.resolve() for p in search_roots}:
        search_roots.append(repo_root)

    candidates: List[Tuple[Optional[str], Path]] = []
    ignored_parts = {".git", "__pycache__", ".ipynb_checkpoints", output_dir.name}
    for root in search_roots:
        for path in root.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in FILE_EXTENSIONS:
                continue
            try:
                if path.resolve().is_relative_to(output_dir.resolve()):
                    continue
            except OSError:
                pass
            if any(part in ignored_parts for part in path.parts):
                continue
            split = infer_split(path)
            if split or root.resolve() == data_root.resolve():
                candidates.append((split, path))

    seen = set()
    deduped: List[Tuple[Optional[str], Path]] = []
    for split, path in sorted(candidates, key=lambda item: (item[0] or "auto", str(item[1]))):
        key = (split, path.resolve())
        if key not in seen:
            deduped.append((split, path))
            seen.add(key)
    return deduped


def read_json_records(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        obj = json.load(f)
    if isinstance(obj, list):
        return [r for r in obj if isinstance(r, dict)]
    if not isinstance(obj, dict):
        return []

    # Common compact format: {"raw": [...], "norm": [...], "lang": [...]}
    if "raw" in obj and isinstance(obj["raw"], list):
        rows = []
        raw_values = obj.get("raw", [])
        norm_values = obj.get("norm", [None] * len(raw_values))
        lang_values = obj.get("lang", obj.get("languages", [None] * len(raw_values)))
        pred_values = obj.get("pred")
        for idx, raw in enumerate(raw_values):
            row = {
                "raw": raw,
                "norm": norm_values[idx] if idx < len(norm_values) else None,
                "lang": lang_values[idx] if isinstance(lang_values, list) and idx < len(lang_values) else lang_values,
            }
            if isinstance(pred_values, list) and idx < len(pred_values):
                row["pred"] = pred_values[idx]
            rows.append(row)
        return rows

    # Split-nested format: {"train": [...], "dev": [...]} is handled by caller
    records = []
    for value in obj.values():
        if isinstance(value, list):
            records.extend([r for r in value if isinstance(r, dict)])
    return records


def read_jsonl_records(path: Path) -> List[Dict[str, Any]]:
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no} is not valid JSONL: {exc}") from exc
            if isinstance(obj, dict):
                records.append(obj)
    return records


def read_records(path: Path) -> List[Dict[str, Any]]:
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path).to_dict(orient="records")
    if path.suffix.lower() == ".jsonl":
        return read_jsonl_records(path)
    if path.suffix.lower() == ".json":
        return read_json_records(path)
    return []


def read_records_by_split(path: Path, default_split: Optional[str]) -> List[Tuple[str, List[Dict[str, Any]]]]:
    """Read a file and preserve split keys when a JSON file contains them."""
    if path.suffix.lower() != ".json":
        return [(default_split or "unknown", read_records(path))]

    with path.open("r", encoding="utf-8") as f:
        obj = json.load(f)
    if isinstance(obj, dict):
        split_records = []
        for key in ["train", "dev", "valid", "validation", "test"]:
            if key in obj and isinstance(obj[key], list):
                split = "dev" if key in {"valid", "validation"} else key
                split_records.append((split, [r for r in obj[key] if isinstance(r, dict)]))
        if split_records:
            return split_records
    return [(default_split or "unknown", read_json_records(path))]


def normalize_lang(value: Any, token_id: int = 0) -> str:
    if isinstance(value, (list, tuple, np.ndarray)):
        if len(value) == 0:
            return "unknown"
        if len(value) > token_id:
            return str(value[token_id])
        return str(value[0])
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "unknown"
    return str(value)


def value_to_tokens(value: Any) -> Optional[List[Optional[str]]]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if isinstance(value, str):
        stripped = value.strip()
        if stripped == "":
            return []
        # If a CSV stores a JSON list as text, parse it before falling back to whitespace splitting.
        if stripped.startswith("[") and stripped.endswith("]"):
            try:
                parsed = json.loads(stripped)
                if isinstance(parsed, list):
                    return [None if x is None else str(x) for x in parsed]
            except json.JSONDecodeError:
                pass
        return stripped.split()
    if isinstance(value, (list, tuple, np.ndarray)):
        return [None if x is None else str(x) for x in value]
    return str(value).strip().split()


def flatten_records(records: Sequence[Dict[str, Any]], split: str, source: Path) -> Tuple[pd.DataFrame, Dict[str, int]]:
    rows: List[Dict[str, Any]] = []
    stats = Counter()
    for sent_idx, record in enumerate(records):
        raw_tokens = value_to_tokens(record.get("raw"))
        norm_tokens = value_to_tokens(record.get("norm"))
        if raw_tokens is None:
            stats["missing_raw"] += 1
            continue
        has_norm = norm_tokens is not None
        if norm_tokens is None:
            norm_tokens = [None] * len(raw_tokens)

        if len(raw_tokens) != len(norm_tokens):
            stats["unaligned_sentence"] += 1
            max_len = max(len(raw_tokens), len(norm_tokens))
            raw_tokens = raw_tokens + [None] * (max_len - len(raw_tokens))
            norm_tokens = norm_tokens + [None] * (max_len - len(norm_tokens))

        lang_value = record.get("lang", record.get("languages", record.get("language")))
        for token_id, (raw, norm) in enumerate(zip(raw_tokens, norm_tokens)):
            if raw is None:
                continue
            changed = None if not has_norm or norm is None else int(str(raw) != str(norm))
            rows.append(
                {
                    "split": split,
                    "source_file": str(source),
                    "sent_id": f"{source.stem}:{sent_idx}",
                    "token_id": token_id,
                    "lang": normalize_lang(lang_value, token_id),
                    "raw": str(raw),
                    "norm": None if norm is None else str(norm),
                    "changed": changed,
                }
            )
    return pd.DataFrame(rows), dict(stats)


def load_all_data(data_root: Path, repo_root: Path, output_dir: Path) -> pd.DataFrame:
    files = find_data_files(data_root, repo_root, output_dir)
    if not files:
        raise FileNotFoundError(
            "No train/dev/test files were found. Put .json, .jsonl, or .csv files under "
            f"{data_root}, or pass --data-root to the directory that contains MultiLexNorm data."
        )

    log("Found data files:")
    for split, path in files:
        log(f"  - {split or 'auto'}: {path}")

    frames = []
    for default_split, path in files:
        for split, records in read_records_by_split(path, default_split):
            frame, stats = flatten_records(records, split, path)
            log(f"Loaded {len(frame):,} token rows from {path.name} as {split}; notes={stats}")
            if not frame.empty:
                frames.append(frame)
    if not frames:
        raise ValueError("Data files were found, but no token rows could be loaded. Check raw/norm column names.")
    df = pd.concat(frames, ignore_index=True)
    df["lang"] = df["lang"].replace({"nan": "unknown", "None": "unknown"})
    return df


def utf8_len(text: Any) -> int:
    return len(str(text).encode("utf-8"))


def char_len(text: Any) -> int:
    return len(str(text))


def safe_ratio(num: float, den: float) -> float:
    return 0.0 if den == 0 else float(num) / float(den)


def char_script_counts(text: str) -> Counter:
    counts = Counter()
    for ch in str(text):
        if ch.isspace() or unicodedata.category(ch).startswith("P"):
            continue
        code = ord(ch)
        name = unicodedata.name(ch, "")
        if "LATIN" in name:
            counts["latin"] += 1
        elif 0xAC00 <= code <= 0xD7AF or 0x1100 <= code <= 0x11FF or 0x3130 <= code <= 0x318F:
            counts["hangul"] += 1
        elif 0x3040 <= code <= 0x30FF or 0x31F0 <= code <= 0x31FF or 0x4E00 <= code <= 0x9FFF:
            counts["japanese"] += 1
        elif 0x0E00 <= code <= 0x0E7F:
            counts["thai"] += 1
        elif ch.isdigit():
            counts["digit"] += 1
        else:
            counts["other"] += 1
    return counts


def infer_script_group(lang: str, ratios: Dict[str, float]) -> str:
    if lang in LATIN_LANGS:
        return "Latin"
    if lang in NON_LATIN_LANGS:
        return "Non-Latin"
    if ratios.get("latin_char_ratio", 0.0) >= 0.7:
        return "Latin"
    non_latin = ratios.get("hangul_char_ratio", 0.0) + ratios.get("japanese_char_ratio", 0.0) + ratios.get("thai_char_ratio", 0.0)
    if non_latin >= 0.5:
        return "Non-Latin"
    return "Mixed"


def compute_script_stats(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for lang, group in df.groupby("lang"):
        counts = Counter()
        for token in group["raw"].dropna().astype(str):
            counts.update(char_script_counts(token))
        total = sum(counts.values())
        ratios = {
            "latin_char_ratio": safe_ratio(counts["latin"], total),
            "hangul_char_ratio": safe_ratio(counts["hangul"], total),
            "japanese_char_ratio": safe_ratio(counts["japanese"], total),
            "thai_char_ratio": safe_ratio(counts["thai"], total),
            "other_char_ratio": safe_ratio(counts["other"], total),
        }
        rows.append({"lang": lang, "script_group": infer_script_group(lang, ratios), "char_count": total, **ratios})
    return pd.DataFrame(rows).sort_values("lang")


def top_mfr_coverage(group: pd.DataFrame) -> float:
    changed = group[group["changed"] == 1]
    if changed.empty:
        return 0.0
    covered = 0
    for _, raw_group in changed.groupby("raw"):
        covered += raw_group["norm"].value_counts(dropna=True).max()
    return covered / len(changed)


def entropy_from_counts(counts: Sequence[int]) -> float:
    total = sum(counts)
    if total == 0:
        return 0.0
    probs = [c / total for c in counts if c > 0]
    return -sum(p * math.log2(p) for p in probs)


def compute_language_stats(df: pd.DataFrame, script_stats: pd.DataFrame) -> pd.DataFrame:
    script_map = dict(zip(script_stats["lang"], script_stats["script_group"]))
    rows = []
    train_dev = df[df["norm"].notna()].copy()
    for lang, group in train_dev.groupby("lang"):
        token_count = len(group)
        changed_count = int(pd.to_numeric(group["changed"], errors="coerce").fillna(0).sum())
        raw_norm_counts = group.groupby("raw")["norm"].nunique(dropna=True)
        ambiguous_count = int((raw_norm_counts > 1).sum())
        raw_len = group["raw"].astype(str).map(char_len)
        norm_len = group["norm"].astype(str).map(char_len)
        raw_bytes = group["raw"].astype(str).map(utf8_len)
        norm_bytes = group["norm"].astype(str).map(utf8_len)
        rows.append(
            {
                "lang": lang,
                "sentence_count": group["sent_id"].nunique(),
                "token_count": token_count,
                "unique_raw_count": group["raw"].nunique(dropna=True),
                "unique_norm_count": group["norm"].nunique(dropna=True),
                "changed_token_count": changed_count,
                "norm_rate": safe_ratio(changed_count, token_count),
                "unchanged_rate": 1.0 - safe_ratio(changed_count, token_count),
                "avg_raw_char_len": raw_len.mean(),
                "avg_norm_char_len": norm_len.mean(),
                "avg_raw_utf8_byte_len": raw_bytes.mean(),
                "avg_norm_utf8_byte_len": norm_bytes.mean(),
                "avg_raw_byte_per_char": (raw_bytes / raw_len.replace(0, np.nan)).mean(),
                "raw_has_space_ratio": group["raw"].astype(str).str.contains(r"\s", regex=True).mean(),
                "norm_has_space_ratio": group["norm"].astype(str).str.contains(r"\s", regex=True).mean(),
                "one_to_many_ratio": group["norm"].astype(str).str.contains(r"\s", regex=True).mean(),
                "many_to_one_proxy_ratio": group["raw"].astype(str).str.contains(r"\s", regex=True).mean(),
                "ambiguous_raw_count": ambiguous_count,
                "ambiguous_raw_ratio": safe_ratio(ambiguous_count, group["raw"].nunique(dropna=True)),
                "top_1_mfr_coverage": top_mfr_coverage(group),
                "script_group": script_map.get(lang, "Unknown"),
            }
        )
    return pd.DataFrame(rows).sort_values("lang")


def strip_diacritics(text: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFD", text) if unicodedata.category(ch) != "Mn")


def remove_punct(text: str) -> str:
    return "".join(ch for ch in text if not unicodedata.category(ch).startswith("P") and ch not in APOSTROPHES)


def has_lengthening_reduction(raw: str, norm: str) -> bool:
    def squash(text: str) -> str:
        return re.sub(r"(.)\1{1,}", r"\1", text.lower())

    return squash(raw) == squash(norm) and raw.lower() != norm.lower()


def edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        current = [i]
        for j, cb in enumerate(b, start=1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def classify_normalization(raw: str, norm: str) -> str:
    if " " in norm.strip():
        return "one_to_many"
    if raw.lower() == norm.lower():
        return "same_after_lowercase"
    if remove_punct(raw).lower() == remove_punct(norm).lower():
        return "punctuation_or_apostrophe_change"
    if strip_diacritics(raw).lower() == strip_diacritics(norm).lower():
        return "accent_or_diacritic_change"
    if has_lengthening_reduction(raw, norm):
        return "lengthening_reduction"
    if len(raw) <= max(2, int(len(norm) * 0.6)) and len(norm) - len(raw) >= 2:
        return "abbreviation_or_shortening"
    if edit_distance(raw.lower(), norm.lower()) <= max(2, math.ceil(max(len(raw), len(norm)) * 0.25)):
        return "spelling_edit"
    return "other"


def compute_normalization_type_stats(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    changed = df[(df["changed"] == 1) & df["norm"].notna()].copy()
    if changed.empty:
        return pd.DataFrame(columns=["lang", "type", "count", "ratio"]), changed
    changed["type"] = [classify_normalization(r, n) for r, n in zip(changed["raw"].astype(str), changed["norm"].astype(str))]
    stats = changed.groupby(["lang", "type"]).size().reset_index(name="count")
    totals = stats.groupby("lang")["count"].transform("sum")
    stats["ratio"] = stats["count"] / totals
    return stats.sort_values(["lang", "type"]), changed


def build_mfr_lookup(train_df: pd.DataFrame) -> Dict[str, Dict[str, str]]:
    lookup: Dict[str, Dict[str, str]] = {}
    for lang, group in train_df[train_df["norm"].notna()].groupby("lang"):
        raw_map = {}
        for raw, raw_group in group.groupby("raw"):
            counts = raw_group["norm"].value_counts(dropna=True)
            if not counts.empty:
                raw_map[str(raw)] = str(counts.index[0])
        lookup[lang] = raw_map
    return lookup


def compute_mfr_by_language(df: pd.DataFrame) -> pd.DataFrame:
    train_df = df[df["split"] == "train"].copy()
    dev_df = df[(df["split"] == "dev") & df["norm"].notna()].copy()
    if train_df.empty or dev_df.empty:
        log("Skipping MFR evaluation because train or dev data is unavailable.")
        return pd.DataFrame(columns=["lang", "token_count", "lai_accuracy", "accuracy", "err"])

    lookup = build_mfr_lookup(train_df)
    rows = []
    for lang, group in dev_df.groupby("lang"):
        lang_lookup = lookup.get(lang, {})
        pred = group["raw"].astype(str).map(lambda raw: lang_lookup.get(raw, raw))
        norm = group["norm"].astype(str)
        raw = group["raw"].astype(str)
        token_count = len(group)
        lai_acc = float((raw == norm).mean())
        acc = float((pred == norm).mean())
        err = 0.0 if math.isclose(1.0 - lai_acc, 0.0) else (acc - lai_acc) / (1.0 - lai_acc) * 100.0
        rows.append({"lang": lang, "token_count": token_count, "lai_accuracy": lai_acc, "accuracy": acc, "err": err})
    return pd.DataFrame(rows).sort_values("lang")


def write_examples(changed_df: pd.DataFrame, output_dir: Path, max_per_lang: int) -> None:
    if changed_df.empty:
        pd.DataFrame(columns=["lang", "raw", "norm", "type"]).to_csv(output_dir / "examples_changed_tokens.csv", index=False)
        return
    examples = (
        changed_df.sort_values(["lang", "type", "raw"])
        .groupby("lang")
        .head(max_per_lang)[["lang", "raw", "norm", "type"]]
    )
    examples.to_csv(output_dir / "examples_changed_tokens.csv", index=False, encoding="utf-8-sig")


def write_replacement_tables(df: pd.DataFrame, output_dir: Path) -> None:
    changed = df[(df["changed"] == 1) & df["norm"].notna()].copy()
    if changed.empty:
        pd.DataFrame(columns=["lang", "raw", "norm", "count"]).to_csv(output_dir / "top_replacements_by_language.csv", index=False)
        pd.DataFrame(columns=["lang", "raw", "norm_candidates", "counts", "entropy"]).to_csv(output_dir / "ambiguous_replacements.csv", index=False)
        return

    repl = changed.groupby(["lang", "raw", "norm"]).size().reset_index(name="count")
    top = repl.sort_values(["lang", "count"], ascending=[True, False]).groupby("lang").head(30)
    top.to_csv(output_dir / "top_replacements_by_language.csv", index=False, encoding="utf-8-sig")

    rows = []
    for (lang, raw), group in repl.groupby(["lang", "raw"]):
        if group["norm"].nunique() <= 1:
            continue
        counts = group.sort_values("count", ascending=False)
        rows.append(
            {
                "lang": lang,
                "raw": raw,
                "norm_candidates": " | ".join(counts["norm"].astype(str).tolist()),
                "counts": " | ".join(counts["count"].astype(str).tolist()),
                "entropy": entropy_from_counts(counts["count"].tolist()),
            }
        )
    ambiguous = pd.DataFrame(rows, columns=["lang", "raw", "norm_candidates", "counts", "entropy"])
    if not ambiguous.empty:
        ambiguous = ambiguous.sort_values(["lang", "entropy"], ascending=[True, False])
    ambiguous.to_csv(output_dir / "ambiguous_replacements.csv", index=False, encoding="utf-8-sig")


def save_bar(df: pd.DataFrame, x: str, y: str, title: str, ylabel: str, path: Path) -> None:
    if df.empty or y not in df.columns:
        return
    data = df.sort_values(y, ascending=False)
    plt.figure(figsize=(max(8, len(data) * 0.55), 5))
    plt.bar(data[x].astype(str), data[y], color="#4C78A8")
    plt.title(title)
    plt.xlabel("Language")
    plt.ylabel(ylabel)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


def save_stacked_type_plot(type_stats: pd.DataFrame, path: Path) -> None:
    if type_stats.empty:
        return
    pivot = type_stats.pivot_table(index="lang", columns="type", values="ratio", fill_value=0.0)
    pivot = pivot.loc[pivot.sum(axis=1).sort_values(ascending=False).index]
    plt.figure(figsize=(max(9, len(pivot) * 0.6), 6))
    bottom = np.zeros(len(pivot))
    colors = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2", "#B279A2", "#FF9DA6", "#9D755D"]
    for idx, col in enumerate(pivot.columns):
        values = pivot[col].to_numpy()
        plt.bar(pivot.index.astype(str), values, bottom=bottom, label=col, color=colors[idx % len(colors)])
        bottom += values
    plt.title("Normalization Type Distribution by Language")
    plt.xlabel("Language")
    plt.ylabel("Ratio among changed tokens")
    plt.xticks(rotation=45, ha="right")
    plt.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


def save_script_group_comparison(language_stats: pd.DataFrame, mfr_stats: pd.DataFrame, path: Path) -> None:
    if language_stats.empty:
        return
    merged = language_stats.copy()
    if not mfr_stats.empty:
        merged = merged.merge(mfr_stats[["lang", "err"]], on="lang", how="left")
    else:
        merged["err"] = np.nan
    group = (
        merged.groupby("script_group")
        .agg(norm_rate=("norm_rate", "mean"), avg_raw_utf8_byte_len=("avg_raw_utf8_byte_len", "mean"), mfr_err=("err", "mean"))
        .reset_index()
    )
    if group.empty:
        return
    metrics = ["norm_rate", "avg_raw_utf8_byte_len", "mfr_err"]
    labels = ["Mean norm rate", "Mean raw UTF-8 bytes", "Mean MFR ERR"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, metric, label in zip(axes, metrics, labels):
        ax.bar(group["script_group"], group[metric], color="#4C78A8")
        ax.set_title(label)
        ax.set_xlabel("Script group")
        ax.set_ylabel(label)
        ax.tick_params(axis="x", rotation=20)
    fig.suptitle("Latin vs Non-Latin Group Comparison")
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


def save_figures(language_stats: pd.DataFrame, type_stats: pd.DataFrame, mfr_stats: pd.DataFrame, figures_dir: Path) -> None:
    save_bar(language_stats, "lang", "token_count", "Token Count by Language", "Token count", figures_dir / "01_token_count_by_language.png")
    save_bar(language_stats, "lang", "norm_rate", "Normalization Rate by Language", "Normalization rate", figures_dir / "02_norm_rate_by_language.png")
    if not mfr_stats.empty:
        save_bar(mfr_stats, "lang", "err", "MFR ERR by Language", "ERR", figures_dir / "03_mfr_err_by_language.png")
    save_bar(
        language_stats,
        "lang",
        "avg_raw_utf8_byte_len",
        "Average Raw UTF-8 Byte Length by Language",
        "Average UTF-8 byte length",
        figures_dir / "04_utf8_byte_length_by_language.png",
    )
    save_script_group_comparison(language_stats, mfr_stats, figures_dir / "05_script_group_comparison.png")
    save_stacked_type_plot(type_stats, figures_dir / "06_normalization_type_distribution.png")


def percent(value: Any) -> str:
    if value is None or (isinstance(value, float) and (pd.isna(value) or np.isinf(value))):
        return "계산 불가"
    return f"{float(value) * 100:.1f}%"


def write_summary(
    df: pd.DataFrame,
    language_stats: pd.DataFrame,
    script_stats: pd.DataFrame,
    mfr_stats: pd.DataFrame,
    output_dir: Path,
) -> None:
    if language_stats.empty:
        text = "# MultiLexNorm2026 EDA Summary\n\n분석 가능한 train/dev 정답 데이터가 없어 요약 수치를 계산할 수 없습니다.\n"
        (output_dir / "eda_summary.md").write_text(text, encoding="utf-8")
        return

    min_norm = language_stats["norm_rate"].min()
    max_norm = language_stats["norm_rate"].max()
    min_lang = language_stats.loc[language_stats["norm_rate"].idxmin(), "lang"]
    max_lang = language_stats.loc[language_stats["norm_rate"].idxmax(), "lang"]
    min_tokens = int(language_stats["token_count"].min())
    max_tokens = int(language_stats["token_count"].max())
    min_tok_lang = language_stats.loc[language_stats["token_count"].idxmin(), "lang"]
    max_tok_lang = language_stats.loc[language_stats["token_count"].idxmax(), "lang"]

    group_stats = language_stats.groupby("script_group").agg(
        languages=("lang", "nunique"),
        norm_rate=("norm_rate", "mean"),
        byte_len=("avg_raw_utf8_byte_len", "mean"),
    )
    latin_line = "계산 불가"
    non_latin_line = "계산 불가"
    if "Latin" in group_stats.index:
        latin_line = f"Latin 평균 정규화 비율 {percent(group_stats.loc['Latin', 'norm_rate'])}, 평균 raw UTF-8 byte 길이 {group_stats.loc['Latin', 'byte_len']:.2f}"
    if "Non-Latin" in group_stats.index:
        non_latin_line = f"Non-Latin 평균 정규화 비율 {percent(group_stats.loc['Non-Latin', 'norm_rate'])}, 평균 raw UTF-8 byte 길이 {group_stats.loc['Non-Latin', 'byte_len']:.2f}"

    if mfr_stats.empty:
        mfr_sentence = "dev set 또는 train set이 없어 MFR baseline의 언어별 ERR은 계산 불가로 남겼다."
    else:
        best = mfr_stats.loc[mfr_stats["err"].idxmax()]
        worst = mfr_stats.loc[mfr_stats["err"].idxmin()]
        mfr_sentence = (
            f"MFR ERR은 언어별로 {worst['lang']} {worst['err']:.1f}에서 {best['lang']} {best['err']:.1f}까지 차이를 보였다. "
            "이는 반복적으로 등장하는 raw→norm 치환이 많은 언어에서는 lookup 기반 방법이 강하고, "
            "문맥 의존적이거나 ambiguous raw가 많은 언어에서는 단순 lookup의 한계가 커진다는 점을 보여준다."
        )

    test_df = df[df["split"] == "test"]
    test_sentence = "test set 없음"
    if not test_df.empty:
        test_sentence = f"test set은 총 {len(test_df):,}개 raw token을 포함하며, 정답 norm이 없는 경우 raw/token 규모 중심으로만 집계했다."

    text = f"""# MultiLexNorm2026 EDA Summary

## 분석 목적

이 EDA는 MultiLexNorm2026을 단일한 데이터셋으로만 보지 않고, 언어별 문자 체계와 정규화 양상이 실제로 얼마나 다른지 확인하기 위해 수행했다. 특히 보고서의 “Language-wise Data Analysis and Motivation for Language-specific Modeling” 절에서 언어별 학습 및 문자계열별 fallback 전략의 근거로 사용할 수 있도록 token-level 통계, 정규화 유형, MFR baseline 결과를 함께 계산했다.

## 데이터 규모와 정규화 비율

언어별 token 수는 {min_tok_lang} {min_tokens:,}개에서 {max_tok_lang} {max_tokens:,}개까지 차이를 보였다. 정규화 비율은 {min_lang} {percent(min_norm)}에서 {max_lang} {percent(max_norm)}까지 분포했다. 따라서 각 언어는 학습 가능한 예시의 양뿐 아니라 실제로 모델이 수정해야 하는 token의 비율도 다르며, 동일한 학습 설정을 모든 언어에 적용하면 일부 언어에서는 과소학습 또는 과도한 수정 위험이 생길 수 있다.

## 문자 체계 차이

문자계열별 평균을 보면 {latin_line}였고, {non_latin_line}였다. UTF-8 byte 길이는 ByT5처럼 byte 단위 입력을 사용하는 모델에서 직접적인 sequence 부담으로 이어질 수 있다. 한국어, 일본어, 태국어처럼 비라틴 문자가 많은 언어는 같은 글자 수라도 byte 길이가 커질 수 있으므로 segmentation 및 generation 난도가 라틴 기반 언어와 다르게 나타날 수 있다.

## 정규화 유형과 MFR baseline

정규화된 token은 대소문자 차이, 구두점/아포스트로피 변화, diacritic 변화, 반복 문자 축소, abbreviation/shortening, spelling edit, one-to-many 등으로 분류했다. 언어별 유형 분포가 다르면 모델이 배워야 하는 변환 규칙도 달라지므로, 단일 모델이 모든 언어의 오류 양상을 균일하게 처리한다고 가정하기 어렵다.

{mfr_sentence}

## 모델링 전략으로의 연결

위 결과는 MultiLexNorm2026에서 언어별 데이터 규모, 정규화 비율, 문자 체계, 정규화 유형이 모두 다르다는 점을 보여준다. 따라서 초기에는 언어별 모델 학습을 시도하는 것이 타당하며, 최종 시스템에서는 라틴계열 언어에 가장 안정적인 학습 모델을 적용하고 비라틴계열 언어에는 MFR fallback을 적용하는 전략이 합리적이다. 이 전략은 라틴 언어의 상대적으로 안정적인 byte 길이와 학습 기반 일반화 가능성을 활용하면서, 비라틴 언어에서 byte 부담과 데이터 희소성으로 인해 neural model이 불안정해질 수 있는 경우를 lookup 기반의 보수적 예측으로 보완한다.

## Test Set

{test_sentence}
"""
    (output_dir / "eda_summary.md").write_text(text, encoding="utf-8")


def save_test_raw_stats(df: pd.DataFrame, output_dir: Path) -> None:
    test_df = df[df["split"] == "test"].copy()
    if test_df.empty:
        return
    rows = []
    for lang, group in test_df.groupby("lang"):
        raw_len = group["raw"].astype(str).map(char_len)
        raw_bytes = group["raw"].astype(str).map(utf8_len)
        rows.append(
            {
                "lang": lang,
                "sentence_count": group["sent_id"].nunique(),
                "token_count": len(group),
                "unique_raw_count": group["raw"].nunique(dropna=True),
                "avg_raw_char_len": raw_len.mean(),
                "avg_raw_utf8_byte_len": raw_bytes.mean(),
                "avg_raw_byte_per_char": (raw_bytes / raw_len.replace(0, np.nan)).mean(),
            }
        )
    pd.DataFrame(rows).sort_values("lang").to_csv(output_dir / "test_raw_stats.csv", index=False, encoding="utf-8-sig")


def main() -> None:
    args = parse_args()
    data_root = Path(args.data_root)
    repo_root = Path(args.repo_root)
    output_dir = Path(args.output_dir)
    figures_dir = ensure_output_dirs(output_dir)

    log("Step 1/5: loading and flattening data")
    df = load_all_data(data_root, repo_root, output_dir)
    token_path = output_dir / "token_level_data.csv"
    df[["sent_id", "token_id", "lang", "raw", "norm", "changed", "split"]].to_csv(token_path, index=False, encoding="utf-8-sig")
    log(f"Token-level dataframe: {len(df):,} rows, columns={list(df.columns)}")

    log("Step 2/5: computing language, script, and normalization-type statistics")
    script_stats = compute_script_stats(df)
    language_stats = compute_language_stats(df, script_stats)
    type_stats, changed_df = compute_normalization_type_stats(df)
    script_stats.to_csv(output_dir / "script_stats.csv", index=False, encoding="utf-8-sig")
    language_stats.to_csv(output_dir / "language_stats.csv", index=False, encoding="utf-8-sig")
    type_stats.to_csv(output_dir / "normalization_type_stats.csv", index=False, encoding="utf-8-sig")
    save_test_raw_stats(df, output_dir)

    log("Step 3/5: evaluating language-wise MFR baseline")
    mfr_stats = compute_mfr_by_language(df)
    mfr_stats.to_csv(output_dir / "mfr_by_language.csv", index=False, encoding="utf-8-sig")

    log("Writing example and replacement tables")
    write_examples(changed_df, output_dir, args.max_examples_per_lang)
    write_replacement_tables(df, output_dir)

    log("Step 4/5: saving figures")
    save_figures(language_stats, type_stats, mfr_stats, figures_dir)

    log("Step 5/5: writing Korean report summary")
    write_summary(df, language_stats, script_stats, mfr_stats, output_dir)

    log("Finished. Generated outputs:")
    for path in sorted(output_dir.glob("*")):
        if path.is_file():
            log(f"  - {path}")
    for path in sorted(figures_dir.glob("*.png")):
        log(f"  - {path}")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as exc:
        log(f"ERROR: {exc}")
        raise SystemExit(1) from exc
