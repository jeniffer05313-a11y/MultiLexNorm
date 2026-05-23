#!/usr/bin/env python
"""Train/evaluate one MultiLexNorm2026 language with optional synthetic ByT5 pretraining."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import re
import shutil
import unicodedata
import warnings
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from datasets import Dataset, load_dataset
from tqdm.auto import tqdm
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    set_seed,
)

try:
    from huggingface_hub import login as hf_login
except Exception:  # pragma: no cover - optional in older environments
    hf_login = None

try:
    from unidecode import unidecode
except Exception:  # pragma: no cover
    unidecode = None


SENTINEL_LEFT = "<extra_id_0>"
SENTINEL_RIGHT = "<extra_id_1>"
INVALID_SPECIAL_RE = re.compile(r"<extra_id_\d+>|<pad>|</s>|<unk>", re.IGNORECASE)
LATIN_LANGS = {"en", "hr", "de", "nl", "sl", "sr", "da", "it", "vi", "es", "fr", "pt"}


@dataclass
class RowExample:
    raw_tokens: List[str]
    norm_tokens: List[str]
    raw_original: Any
    norm_original: Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lang", required=True, help="Language code, e.g. en, de, nl, vi, ko, th, ja")
    parser.add_argument("--model_name", default="google/byt5-small")
    parser.add_argument("--output_dir", default="/content/drive/MyDrive/인지개과제/results")
    parser.add_argument("--run_name", default="synth_byt5")
    parser.add_argument("--use_synthetic_pretrain", action="store_true")
    parser.add_argument("--synthetic_multiplier", type=int, default=5)
    parser.add_argument("--synthetic_steps", type=int, default=2000)
    parser.add_argument("--finetune_epochs", type=float, default=10)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--lr_synth", type=float, default=5e-4)
    parser.add_argument("--lr_finetune", type=float, default=1e-4)
    parser.add_argument("--max_input_length", type=int, default=256)
    parser.add_argument("--max_target_length", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--changed_only", action="store_true")
    parser.add_argument("--include_unchanged_ratio", type=float, default=0.2)
    parser.add_argument("--variant", choices=["native", "decompose", "latin", "safe"], default="native")
    parser.add_argument("--eval_only", action="store_true")
    parser.add_argument("--checkpoint_path", default=None)
    parser.add_argument("--disable_post_filter", action="store_true")
    parser.add_argument("--dataset_name", default="weerayut/multilexnorm2026-dev-pub")
    parser.add_argument("--mixed_finetune_synth_ratio", type=float, default=0.0)
    parser.add_argument("--max_synthetic_examples", type=int, default=0, help="0 means no explicit cap")
    return parser.parse_args()


def make_unique_run_dir(output_root: Path, base_name: str) -> Path:
    candidate = output_root / base_name
    if not candidate.exists() or not any(candidate.iterdir()):
        return candidate
    for idx in range(2, 1000):
        next_candidate = output_root / f"{base_name}_{idx}"
        if not next_candidate.exists():
            print(f"Run directory already exists; using {next_candidate} to avoid overwriting.")
            return next_candidate
    raise RuntimeError(f"Could not find an unused run directory for {base_name}")


def maybe_login_huggingface() -> None:
    token = os.environ.get("HF_TOKEN")
    if token and hf_login is not None:
        print("Logging in to HuggingFace with HF_TOKEN from the environment.")
        hf_login(token=token)
    else:
        print("HF_TOKEN not set. Continuing without explicit HuggingFace login.")


def import_utils() -> Tuple[Optional[Callable], Optional[Callable], Optional[Callable]]:
    try:
        import sys

        if "/content" not in sys.path:
            sys.path.append("/content")
        from utils import counting, evaluate, mfr

        print("Using evaluate/counting/mfr from utils.py.")
        return evaluate, counting, mfr
    except Exception as exc:
        print(f"utils.py helpers unavailable ({exc}). Using compatible fallbacks.")
        return None, None, None


def row_to_tokens(value: Any) -> Optional[List[str]]:
    if value is None:
        return None
    if isinstance(value, (list, tuple, np.ndarray)):
        return [str(x) for x in value]
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return []
        return stripped.split()
    return str(value).strip().split()


def reconstruct_like(original: Any, tokens: Sequence[str]) -> Any:
    if isinstance(original, (list, tuple, np.ndarray)):
        return list(tokens)
    return " ".join(tokens)


def prepare_rows(df: pd.DataFrame, lang: str) -> Tuple[List[RowExample], Dict[str, int]]:
    lang_df = df[df["lang"] == lang].copy()
    stats = {"rows_seen": int(len(lang_df)), "skipped_unalignable": 0, "kept": 0}
    rows: List[RowExample] = []
    for record in lang_df.to_dict(orient="records"):
        raw_tokens = row_to_tokens(record.get("raw"))
        norm_tokens = row_to_tokens(record.get("norm"))
        if raw_tokens is None or norm_tokens is None or len(raw_tokens) != len(norm_tokens):
            stats["skipped_unalignable"] += 1
            continue
        rows.append(RowExample(raw_tokens, norm_tokens, record.get("raw"), record.get("norm")))
    stats["kept"] = len(rows)
    return rows, stats


def flatten_sentences(values: Sequence[Any]) -> List[str]:
    out: List[str] = []
    for value in values:
        tokens = row_to_tokens(value) or []
        out.extend(tokens)
    return out


def fallback_evaluate(raw: Sequence[Any], norm: Sequence[Any], pred: Sequence[Any], verbose: bool = True) -> Tuple[float, float, float]:
    raw_flat = flatten_sentences(raw)
    norm_flat = flatten_sentences(norm)
    pred_flat = flatten_sentences(pred)
    n = min(len(raw_flat), len(norm_flat), len(pred_flat))
    if n == 0:
        return 0.0, 0.0, 0.0
    raw_flat, norm_flat, pred_flat = raw_flat[:n], norm_flat[:n], pred_flat[:n]
    lai_acc = sum(r == nrm for r, nrm in zip(raw_flat, norm_flat)) / n
    sys_acc = sum(pr == nrm for pr, nrm in zip(pred_flat, norm_flat)) / n
    err = 0.0 if math.isclose(1.0 - lai_acc, 0.0) else (sys_acc - lai_acc) / (1.0 - lai_acc)
    if verbose:
        print(f"Baseline acc.(LAI): {lai_acc * 100:.2f}")
        print(f"Accuracy:           {sys_acc * 100:.2f}")
        print(f"ERR:                {err * 100:.2f}")
    return lai_acc, sys_acc, err


def safe_evaluate(evaluate_fn: Optional[Callable], raw: Sequence[Any], norm: Sequence[Any], pred: Sequence[Any], verbose: bool = True) -> Tuple[float, float, float]:
    if evaluate_fn is not None:
        try:
            return evaluate_fn(raw, norm, pred)
        except Exception as exc:
            warnings.warn(f"utils.evaluate failed; using fallback evaluator: {exc}")
    return fallback_evaluate(raw, norm, pred, verbose=verbose)


def fallback_counting(records: Iterable[Dict[str, Any]]) -> Dict[str, Counter]:
    counts: Dict[str, Counter] = defaultdict(Counter)
    for record in records:
        raw_tokens = row_to_tokens(record.get("raw")) or []
        norm_tokens = row_to_tokens(record.get("norm")) or []
        if len(raw_tokens) != len(norm_tokens):
            continue
        for raw, norm in zip(raw_tokens, norm_tokens):
            counts[raw][norm] += 1
    return counts


def fallback_mfr(sentence: Any, counts: Dict[str, Counter]) -> Any:
    tokens = row_to_tokens(sentence) or []
    pred = [counts[token].most_common(1)[0][0] if token in counts and counts[token] else token for token in tokens]
    return reconstruct_like(sentence, pred)


def load_transformer(variant: str, lang: str) -> Tuple[Callable[[str], str], Dict[str, str]]:
    warnings_out: Dict[str, str] = {}

    if variant == "native":
        return lambda text: text, warnings_out

    if variant == "safe":
        return lambda text: unicodedata.normalize("NFC", text), warnings_out

    if variant == "latin":
        if unidecode is None:
            warnings_out["variant"] = "unidecode is unavailable; falling back to native."
            return lambda text: text, warnings_out
        warnings_out["variant"] = "latin variant is not invertible; final predictions are evaluated in transformed space."
        return lambda text: unidecode(text), warnings_out

    if variant == "decompose":
        if lang == "ko":
            try:
                from jamo import h2j, j2hcj

                warnings_out["variant"] = "Korean jamo decomposition is not automatically recomposed; final predictions are transformed."
                return lambda text: j2hcj(h2j(text)), warnings_out
            except Exception as exc:
                warnings_out["variant"] = f"jamo unavailable ({exc}); falling back to native."
                return lambda text: text, warnings_out
        warnings_out["variant"] = "decompose variant has no reliable library hook for this language; using character/native fallback."
        return lambda text: unicodedata.normalize("NFD", text), warnings_out

    raise ValueError(f"Unknown variant: {variant}")


def make_marked_input(tokens: Sequence[str], idx: int) -> str:
    marked = list(tokens)
    marked[idx] = f"{SENTINEL_LEFT} {marked[idx]} {SENTINEL_RIGHT}"
    return " ".join(marked)


def make_authentic_examples(
    rows: Sequence[RowExample],
    transform: Callable[[str], str],
    changed_only: bool,
    include_unchanged_ratio: float,
    rng: random.Random,
) -> List[Dict[str, str]]:
    examples: List[Dict[str, str]] = []
    for row in rows:
        for idx, (raw, norm) in enumerate(zip(row.raw_tokens, row.norm_tokens)):
            changed = raw != norm
            if changed_only and not changed and rng.random() > include_unchanged_ratio:
                continue
            if not changed_only and not changed and rng.random() > include_unchanged_ratio:
                continue
            examples.append(
                {
                    "input_text": transform(make_marked_input(row.raw_tokens, idx)),
                    "target_text": transform(norm),
                    "raw": raw,
                    "norm": norm,
                    "source": "authentic",
                }
            )
    return examples


def build_norm_to_noisy(rows: Sequence[RowExample]) -> Dict[str, Counter]:
    mapping: Dict[str, Counter] = defaultdict(Counter)
    for row in rows:
        for raw, norm in zip(row.raw_tokens, row.norm_tokens):
            if raw != norm:
                mapping[norm][raw] += 1
    return mapping


def weighted_choice(counter: Counter, rng: random.Random) -> str:
    items = list(counter.items())
    total = sum(weight for _, weight in items)
    pick = rng.uniform(0, total)
    upto = 0.0
    for item, weight in items:
        upto += weight
        if upto >= pick:
            return item
    return items[-1][0]


def strip_diacritics(text: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFD", text) if unicodedata.category(ch) != "Mn")


def char_noise(token: str, lang: str, rng: random.Random) -> str:
    if len(token) <= 1:
        return token
    chars = list(token)
    conservative = lang not in LATIN_LANGS
    ops = ["repeat", "case"] if conservative else ["delete", "insert", "swap", "repeat", "case", "apostrophe", "diacritic"]
    op = rng.choice(ops)
    pos = rng.randrange(len(chars))
    if op == "delete" and len(chars) > 2:
        del chars[pos]
    elif op == "insert":
        chars.insert(pos, rng.choice(chars))
    elif op == "swap" and len(chars) > 2 and pos < len(chars) - 1:
        chars[pos], chars[pos + 1] = chars[pos + 1], chars[pos]
    elif op == "repeat":
        chars.insert(pos, chars[pos])
    elif op == "case":
        text = "".join(chars)
        return text.lower() if rng.random() < 0.7 else text.capitalize()
    elif op == "apostrophe":
        return "".join(chars).replace("'", "").replace("’", "")
    elif op == "diacritic":
        return strip_diacritics("".join(chars))
    return "".join(chars)


def make_synthetic_examples(
    rows: Sequence[RowExample],
    norm_to_noisy: Dict[str, Counter],
    transform: Callable[[str], str],
    lang: str,
    multiplier: int,
    max_examples: int,
    rng: random.Random,
) -> List[Dict[str, str]]:
    synthetic: List[Dict[str, str]] = []
    if multiplier <= 0:
        return synthetic
    clean_rows = [row for row in rows if row.norm_tokens]
    for _ in tqdm(range(multiplier), desc="Generating synthetic passes"):
        shuffled = list(clean_rows)
        rng.shuffle(shuffled)
        for row in shuffled:
            clean = list(row.norm_tokens)
            if not clean:
                continue
            noisy = list(clean)
            changed_indices: List[int] = []
            for idx, norm in enumerate(clean):
                replace_prob = 0.35 if norm in norm_to_noisy else 0.08
                if rng.random() > replace_prob:
                    continue
                if norm in norm_to_noisy and rng.random() < 0.8:
                    noisy[idx] = weighted_choice(norm_to_noisy[norm], rng)
                else:
                    noisy[idx] = char_noise(norm, lang, rng)
                if noisy[idx] != norm:
                    changed_indices.append(idx)
            if not changed_indices:
                idx = rng.randrange(len(clean))
                noisy[idx] = char_noise(clean[idx], lang, rng)
                if noisy[idx] != clean[idx]:
                    changed_indices.append(idx)
            for idx in changed_indices:
                synthetic.append(
                    {
                        "input_text": transform(make_marked_input(noisy, idx)),
                        "target_text": transform(clean[idx]),
                        "raw": noisy[idx],
                        "norm": clean[idx],
                        "source": "synthetic",
                    }
                )
                if max_examples and len(synthetic) >= max_examples:
                    return synthetic
    return synthetic


def tokenize_dataset(examples: List[Dict[str, str]], tokenizer: Any, max_input_length: int, max_target_length: int) -> Dataset:
    dataset = Dataset.from_list(examples)

    def preprocess(batch: Dict[str, List[str]]) -> Dict[str, Any]:
        model_inputs = tokenizer(batch["input_text"], max_length=max_input_length, truncation=True)
        labels = tokenizer(text_target=batch["target_text"], max_length=max_target_length, truncation=True)
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    return dataset.map(preprocess, batched=True, remove_columns=dataset.column_names, desc="Tokenizing")


def make_training_args(
    output_dir: Path,
    run_name: str,
    lr: float,
    batch_size: int,
    grad_accum: int,
    epochs: Optional[float] = None,
    max_steps: int = -1,
) -> Seq2SeqTrainingArguments:
    kwargs = dict(
        output_dir=str(output_dir),
        run_name=run_name,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=lr,
        logging_steps=50,
        save_strategy="epoch" if max_steps < 0 else "steps",
        save_steps=500,
        save_total_limit=2,
        predict_with_generate=True,
        fp16=torch.cuda.is_available(),
        report_to="none",
        max_steps=max_steps,
    )
    if epochs is not None and max_steps < 0:
        kwargs["num_train_epochs"] = epochs
    return Seq2SeqTrainingArguments(**kwargs)


def train_stage(
    model: Any,
    tokenizer: Any,
    examples: List[Dict[str, str]],
    stage_dir: Path,
    stage_name: str,
    lr: float,
    batch_size: int,
    grad_accum: int,
    max_input_length: int,
    max_target_length: int,
    epochs: Optional[float] = None,
    max_steps: int = -1,
) -> Any:
    if not examples:
        print(f"No examples for {stage_name}; skipping.")
        return model
    tokenized = tokenize_dataset(examples, tokenizer, max_input_length, max_target_length)
    args = make_training_args(stage_dir, stage_name, lr, batch_size, grad_accum, epochs=epochs, max_steps=max_steps)
    collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model)
    trainer = Seq2SeqTrainer(model=model, args=args, train_dataset=tokenized, data_collator=collator, tokenizer=tokenizer)
    print(f"Starting {stage_name}: {len(examples)} examples, lr={lr}, max_steps={max_steps}, epochs={epochs}")
    trainer.train()
    trainer.save_model(str(stage_dir / "checkpoint-final"))
    tokenizer.save_pretrained(str(stage_dir / "checkpoint-final"))
    return model


def post_filter_prediction(original_token: str, generated_token: str, lang: str, counts: Optional[Dict[str, Counter]]) -> str:
    candidate = generated_token.strip()
    if not candidate:
        return original_token
    if INVALID_SPECIAL_RE.search(candidate):
        return original_token
    if len(candidate) > max(20, len(original_token) * 4):
        return original_token
    if len(candidate.split()) > 1:
        return original_token
    unseen = counts is not None and original_token not in counts
    suspicious_chars = sum(1 for ch in candidate if unicodedata.category(ch).startswith("C"))
    if unseen and (suspicious_chars > 0 or len(candidate) > max(12, len(original_token) * 3)):
        return original_token
    return candidate


def predict_rows(
    model: Any,
    tokenizer: Any,
    rows: Sequence[RowExample],
    transform: Callable[[str], str],
    lang: str,
    counts: Optional[Dict[str, Counter]],
    max_input_length: int,
    max_target_length: int,
    batch_size: int,
    use_post_filter: bool,
) -> List[Any]:
    device = next(model.parameters()).device
    outputs: List[Any] = []
    model.eval()
    for row in tqdm(rows, desc=f"Predicting {lang}"):
        pred_tokens: List[str] = []
        inputs = [transform(make_marked_input(row.raw_tokens, idx)) for idx in range(len(row.raw_tokens))]
        for start in range(0, len(inputs), batch_size):
            batch_inputs = inputs[start : start + batch_size]
            encoded = tokenizer(batch_inputs, return_tensors="pt", padding=True, truncation=True, max_length=max_input_length).to(device)
            with torch.no_grad():
                generated = model.generate(
                    **encoded,
                    max_length=max_target_length,
                    num_beams=1,
                    do_sample=False,
                )
            decoded = tokenizer.batch_decode(generated, skip_special_tokens=True)
            for offset, text in enumerate(decoded):
                original = row.raw_tokens[start + offset]
                pred = text.strip()
                if use_post_filter:
                    pred = post_filter_prediction(original, pred, lang, counts)
                pred_tokens.append(pred)
        outputs.append(reconstruct_like(row.raw_original, pred_tokens))
    return outputs


def compute_mfr(
    train_df_lang: pd.DataFrame,
    val_rows: Sequence[RowExample],
    counting_fn: Optional[Callable],
    mfr_fn: Optional[Callable],
    evaluate_fn: Optional[Callable],
) -> Tuple[Dict[str, Any], Dict[str, Counter]]:
    records = train_df_lang.to_dict(orient="records")
    counts = counting_fn(records) if counting_fn is not None else fallback_counting(records)
    raw = [row.raw_original for row in val_rows]
    norm = [row.norm_original for row in val_rows]
    if mfr_fn is not None:
        try:
            pred = [mfr_fn(sentence, counts) for sentence in raw]
        except Exception as exc:
            warnings.warn(f"utils.mfr failed; using fallback MFR: {exc}")
            pred = [fallback_mfr(sentence, counts) for sentence in raw]
    else:
        pred = [fallback_mfr(sentence, counts) for sentence in raw]
    lai_acc, acc, err = safe_evaluate(evaluate_fn, raw, norm, pred)
    return {"lai_accuracy": lai_acc, "accuracy": acc, "err": err}, counts


def write_examples_csv(path: Path, raw: Sequence[Any], norm: Sequence[Any], pred: Sequence[Any], limit: int = 100) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows_written = 0
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["raw", "norm", "pred"])
        writer.writeheader()
        for r, n, p in zip(raw, norm, pred):
            if r == n == p:
                continue
            writer.writerow({"raw": json.dumps(r, ensure_ascii=False), "norm": json.dumps(n, ensure_ascii=False), "pred": json.dumps(p, ensure_ascii=False)})
            rows_written += 1
            if rows_written >= limit:
                break


def load_old_byt5_metric(parent_dir: Path, lang: str, evaluate_fn: Optional[Callable], raw: Sequence[Any], norm: Sequence[Any]) -> Optional[Dict[str, float]]:
    old_path = parent_dir / f"final_{lang}_byt5.json"
    if not old_path.exists():
        return None
    with old_path.open("r", encoding="utf-8") as f:
        old = json.load(f)
    old_raw = old.get("raw", raw)
    old_norm = old.get("norm", norm)
    old_pred = old.get("pred")
    if old_pred is None:
        return None
    lai_acc, acc, err = safe_evaluate(evaluate_fn, old_raw, old_norm, old_pred)
    return {"lai_accuracy": lai_acc, "accuracy": acc, "err": err, "path": str(old_path)}


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    np.random.seed(args.seed)
    set_seed(args.seed)
    maybe_login_huggingface()
    evaluate_fn, counting_fn, mfr_fn = import_utils()
    transform, variant_warnings = load_transformer(args.variant, args.lang)

    output_root = Path(args.output_dir)
    run_dir = make_unique_run_dir(output_root, f"{args.lang}_{args.run_name}")
    run_dir.mkdir(parents=True, exist_ok=True)
    parent_final_dir = output_root.parent

    print(f"Loading dataset: {args.dataset_name}")
    data = load_dataset(args.dataset_name)
    train_df = pd.DataFrame(data["train"])
    val_df = pd.DataFrame(data["validation"])
    train_rows, train_stats = prepare_rows(train_df, args.lang)
    val_rows, val_stats = prepare_rows(val_df, args.lang)
    train_df_lang = train_df[train_df["lang"] == args.lang].copy()
    print(f"Train rows: {train_stats}; validation rows: {val_stats}")
    if not val_rows:
        raise RuntimeError(f"No validation rows found for language {args.lang}")

    raw_out = [row.raw_original for row in val_rows]
    norm_out = [row.norm_original for row in val_rows]
    mfr_metrics, counts = compute_mfr(train_df_lang, val_rows, counting_fn, mfr_fn, evaluate_fn)

    config = vars(args).copy()
    config["run_dir"] = str(run_dir)
    config["dataset_name"] = args.dataset_name
    config["variant_warnings"] = variant_warnings
    with (run_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    if args.eval_only:
        if not args.checkpoint_path:
            raise ValueError("--eval_only requires --checkpoint_path")
        checkpoint = args.checkpoint_path
        print(f"Loading checkpoint for eval_only: {checkpoint}")
        tokenizer = AutoTokenizer.from_pretrained(checkpoint)
        model = AutoModelForSeq2SeqLM.from_pretrained(checkpoint)
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.model_name)
        model = AutoModelForSeq2SeqLM.from_pretrained(args.model_name)

        authentic_examples = make_authentic_examples(
            train_rows,
            transform,
            changed_only=args.changed_only,
            include_unchanged_ratio=args.include_unchanged_ratio,
            rng=rng,
        )
        norm_to_noisy = build_norm_to_noisy(train_rows)
        synthetic_examples: List[Dict[str, str]] = []
        if args.use_synthetic_pretrain or args.mixed_finetune_synth_ratio > 0:
            synthetic_examples = make_synthetic_examples(
                train_rows,
                norm_to_noisy,
                transform,
                args.lang,
                args.synthetic_multiplier,
                args.max_synthetic_examples,
                rng,
            )
        print(f"Authentic examples: {len(authentic_examples)}")
        print(f"Synthetic examples: {len(synthetic_examples)}")

        if args.use_synthetic_pretrain:
            model = train_stage(
                model,
                tokenizer,
                synthetic_examples,
                run_dir / "synthetic_pretrain",
                f"{args.lang}-{args.run_name}-synthetic",
                args.lr_synth,
                args.batch_size,
                args.grad_accum,
                args.max_input_length,
                args.max_target_length,
                max_steps=args.synthetic_steps,
            )

        finetune_examples = list(authentic_examples)
        if args.mixed_finetune_synth_ratio > 0 and synthetic_examples:
            mix_n = min(len(synthetic_examples), int(len(authentic_examples) * args.mixed_finetune_synth_ratio))
            finetune_examples.extend(rng.sample(synthetic_examples, mix_n))
            rng.shuffle(finetune_examples)
            print(f"Mixed fine-tuning enabled: added {mix_n} synthetic examples.")

        model = train_stage(
            model,
            tokenizer,
            finetune_examples,
            run_dir / "finetune",
            f"{args.lang}-{args.run_name}-finetune",
            args.lr_finetune,
            args.batch_size,
            args.grad_accum,
            args.max_input_length,
            args.max_target_length,
            epochs=args.finetune_epochs,
        )
        tokenizer.save_pretrained(str(run_dir / "checkpoint-final"))
        model.save_pretrained(str(run_dir / "checkpoint-final"))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    pred_out = predict_rows(
        model,
        tokenizer,
        val_rows,
        transform,
        args.lang,
        counts,
        args.max_input_length,
        args.max_target_length,
        args.batch_size,
        use_post_filter=not args.disable_post_filter,
    )
    lai_acc, accuracy, err = safe_evaluate(evaluate_fn, raw_out, norm_out, pred_out)
    old_metrics = load_old_byt5_metric(parent_final_dir, args.lang, evaluate_fn, raw_out, norm_out)

    result = {
        "raw": raw_out,
        "norm": norm_out,
        "pred": pred_out,
        "ERR": err * 100,
        "Accuracy": accuracy * 100,
        "languages": [args.lang],
    }
    final_path = run_dir / f"final_{args.lang}_byt5_synth.json"
    with final_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    easy_path = parent_final_dir / f"final_{args.lang}_byt5_synth.json"
    easy_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(final_path, easy_path)

    metrics = {
        "language": args.lang,
        "lai_accuracy": lai_acc,
        "accuracy": accuracy,
        "err": err,
        "accuracy_percent": accuracy * 100,
        "err_percent": err * 100,
        "mfr": mfr_metrics,
        "byt5_without_synthetic": old_metrics,
        "difference_from_mfr_err": err - mfr_metrics["err"],
        "train_stats": train_stats,
        "validation_stats": val_stats,
        "variant_warnings": variant_warnings,
        "paths": {"run_final_json": str(final_path), "merge_ready_final_json": str(easy_path)},
    }
    with (run_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    write_examples_csv(run_dir / "examples.csv", raw_out, norm_out, pred_out)

    print("\n=== Summary ===")
    print(f"MFR ERR:                  {mfr_metrics['err'] * 100:.2f}")
    if old_metrics:
        print(f"ByT5 without synthetic:   {old_metrics['err'] * 100:.2f} ({old_metrics['path']})")
    else:
        print("ByT5 without synthetic:   unavailable")
    print(f"ByT5 synth run ERR:       {err * 100:.2f}")
    print(f"Accuracy:                 {accuracy * 100:.2f}")
    print(f"Difference from MFR ERR:  {(err - mfr_metrics['err']) * 100:+.2f}")
    print(f"Saved run outputs to:     {run_dir}")
    print(f"Merge-ready JSON:         {easy_path}")


if __name__ == "__main__":
    main()
