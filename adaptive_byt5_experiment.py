"""Language-adaptive MultiLexNorm2026 experiments.

This script keeps the official record shape (raw/norm/lang/pred), supports
native Latin-script experiments, and reuses nonlatin_transforms.py for
ko/th/ja/vi representation variants.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
import re
import unicodedata

import pandas as pd
from datasets import concatenate_datasets, load_dataset

from nonlatin_transforms import build_restoration_map, restore_text, transform_text
from utils import counting, evaluate, mfr, zip_files_flat


DEFAULT_DATASET = "weerayut/multilexnorm2026-dev-pub"
NONLATIN_LANGS = {"ko", "th", "ja", "vi"}
LATIN_LANGS = {"en", "de", "nl", "da", "it", "es", "sl", "sr", "hr", "vi", "id"}
SENTINEL_START = "<extra_id_0>"
SENTINEL_END = "<extra_id_1>"
SUMMARY_COLUMNS = [
    "lang",
    "variant",
    "model",
    "baseline_acc_lai",
    "accuracy",
    "ERR",
    "output_path",
    "notes",
]


def normalize_gold(raw_token, norm_token):
    return norm_token if norm_token else raw_token


def adaptive_transform(text, lang, variant):
    if lang in NONLATIN_LANGS:
        return transform_text(text, lang, variant)
    if variant == "native":
        return text
    return unicodedata.normalize("NFC", text)


def transform_tokens(tokens, lang, variant):
    return [adaptive_transform(token, lang, variant) for token in tokens]


def make_sentinel_input(tokens, target_index, lang, variant):
    view_tokens = transform_tokens(tokens, lang, variant)
    marked = list(view_tokens)
    marked[target_index] = f"{SENTINEL_START} {marked[target_index]} {SENTINEL_END}"
    return " ".join(marked)


def iter_word_examples(records, lang, variant, changed_only=True, use_context=True):
    for record in records:
        if record.get("lang") != lang:
            continue
        raw_tokens = record.get("raw", [])
        norm_tokens = record.get("norm", [])
        for index, (raw_token, norm_token) in enumerate(zip(raw_tokens, norm_tokens)):
            target = normalize_gold(raw_token, norm_token)
            if changed_only and raw_token == target:
                continue
            source = (
                make_sentinel_input(raw_tokens, index, lang, variant)
                if use_context
                else adaptive_transform(raw_token, lang, variant)
            )
            yield source, adaptive_transform(target, lang, variant), raw_token, target


def build_changed_candidate_views(records, lang, variant):
    candidates = set()
    for _, _, raw_token, target in iter_word_examples(records, lang, variant, changed_only=True):
        if raw_token != target:
            candidates.add(adaptive_transform(raw_token, lang, variant))
            candidates.add(raw_token)
    return candidates


def limit_records_by_token_budget(records, max_tokens):
    if not max_tokens:
        return records
    limited = []
    seen_tokens = 0
    for record in records:
        token_count = len(record.get("raw", []))
        if limited and seen_tokens + token_count > max_tokens:
            break
        limited.append(record)
        seen_tokens += token_count
        if seen_tokens >= max_tokens:
            break
    return limited


def build_adaptive_restoration_map(records, lang, variant):
    if lang in NONLATIN_LANGS:
        return build_restoration_map(records, lang, variant)

    counts = defaultdict(Counter)
    for record in records:
        if record.get("lang") != lang:
            continue
        for raw_token, norm_token in zip(record.get("raw", []), record.get("norm", [])):
            target = normalize_gold(raw_token, norm_token)
            counts[adaptive_transform(target, lang, variant)][target] += 1
    return {view: counter.most_common(1)[0][0] for view, counter in counts.items()}


def restore_prediction(pred_view, raw_token, lang, variant, restoration_map):
    if lang in NONLATIN_LANGS:
        return restore_text(pred_view, raw_token, lang, variant, restoration_map)
    return restoration_map.get(pred_view, pred_view)


def is_plausible_candidate(raw_token, lang):
    if not raw_token:
        return False
    if raw_token.startswith(("http://", "https://", "@")):
        return False
    if re.fullmatch(r"[\W_]+", raw_token, flags=re.UNICODE):
        return False
    if re.search(r"(.)\1{2,}", raw_token):
        return True
    if lang in LATIN_LANGS and re.search(r"[A-Za-z]", raw_token):
        return True
    if lang in {"ko", "th", "ja"} and any(ord(ch) > 127 for ch in raw_token):
        return True
    return False


def conservative_filter(raw_token, pred_token, lang, changed_only=True, candidate_allowed=True):
    pred_token = (pred_token or "").strip()
    if not pred_token:
        return raw_token
    if "\n" in pred_token or "\t" in pred_token:
        return raw_token
    if " " in pred_token and " " not in raw_token:
        return raw_token
    if len(pred_token) > max(len(raw_token) * 3 + 6, 24):
        return raw_token
    if changed_only and not candidate_allowed:
        return raw_token
    if changed_only and pred_token != raw_token and not is_plausible_candidate(raw_token, lang):
        return raw_token
    return pred_token


def build_transformed_training_records(records, lang, variant):
    transformed = []
    for record in records:
        if record.get("lang") != lang:
            continue
        raw_tokens = record.get("raw", [])
        norm_tokens = [normalize_gold(raw, norm) for raw, norm in zip(raw_tokens, record.get("norm", []))]
        transformed.append(
            {
                "raw": transform_tokens(raw_tokens, lang, variant),
                "norm": transform_tokens(norm_tokens, lang, variant),
            }
        )
    return transformed


def predict_mfr(train_records, test_df, lang, variant, changed_only=True, use_filter=True):
    transformed_train = build_transformed_training_records(train_records, lang, variant)
    counts = counting(transformed_train)
    restoration_map = build_adaptive_restoration_map(train_records, lang, variant)
    candidates = build_changed_candidate_views(train_records, lang, variant)

    def predict_row(row):
        if row["lang"] != lang:
            return list(row["raw"])
        raw_views = transform_tokens(row["raw"], lang, variant)
        pred_views = mfr(raw_views, counts)
        restored = []
        for raw_token, raw_view, pred_view in zip(row["raw"], raw_views, pred_views):
            pred_token = restore_prediction(pred_view, raw_token, lang, variant, restoration_map)
            allowed = raw_view in candidates or raw_token in candidates
            if use_filter:
                pred_token = conservative_filter(raw_token, pred_token, lang, changed_only, allowed)
            restored.append(pred_token)
        return restored

    out = test_df.copy()
    out["pred"] = out.apply(predict_row, axis=1)
    return out


def train_byt5(train_records, val_records, lang, variant, output_dir, args):
    try:
        import torch
        from torch.utils.data import Dataset
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, Seq2SeqTrainer, Seq2SeqTrainingArguments
    except ImportError as exc:
        raise RuntimeError("ByT5 training requires torch and transformers. Install requirements-adaptive.txt.") from exc

    class NormDataset(Dataset):
        def __init__(self, examples, tokenizer, max_length, target_max_length):
            self.examples = list(examples)
            self.tokenizer = tokenizer
            self.max_length = max_length
            self.target_max_length = target_max_length

        def __len__(self):
            return len(self.examples)

        def __getitem__(self, idx):
            source, target = self.examples[idx][:2]
            source_enc = self.tokenizer(
                source,
                max_length=self.max_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            target_enc = self.tokenizer(
                target,
                max_length=self.target_max_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            labels = target_enc["input_ids"].squeeze()
            labels[labels == self.tokenizer.pad_token_id] = -100
            return {
                "input_ids": source_enc["input_ids"].squeeze(),
                "attention_mask": source_enc["attention_mask"].squeeze(),
                "labels": labels,
            }

    train_examples = list(iter_word_examples(train_records, lang, variant, args.changed_only, args.use_context))
    val_examples = list(iter_word_examples(val_records, lang, variant, args.changed_only, args.use_context))
    if args.max_train_examples:
        train_examples = train_examples[: args.max_train_examples]
    if args.max_eval_examples:
        val_examples = val_examples[: args.max_eval_examples]
    if not train_examples:
        raise ValueError(f"No training examples for lang={lang}, variant={variant}.")

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.base_model)
    output_dir.mkdir(parents=True, exist_ok=True)

    training_kwargs = {
        "output_dir": str(output_dir),
        "num_train_epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": args.batch_size,
        "logging_steps": 25,
        "save_strategy": "epoch",
        "predict_with_generate": True,
        "fp16": torch.cuda.is_available() and args.fp16,
        "report_to": [],
    }
    if val_examples:
        training_kwargs["eval_strategy"] = "epoch"
    else:
        training_kwargs["eval_strategy"] = "no"

    try:
        training_args = Seq2SeqTrainingArguments(**training_kwargs)
    except TypeError:
        training_kwargs["evaluation_strategy"] = training_kwargs.pop("eval_strategy")
        training_args = Seq2SeqTrainingArguments(**training_kwargs)

    trainer_kwargs = {
        "model": model,
        "args": training_args,
        "train_dataset": NormDataset(train_examples, tokenizer, args.max_length, args.target_max_length),
        "eval_dataset": NormDataset(val_examples, tokenizer, args.max_length, args.target_max_length) if val_examples else None,
        "processing_class": tokenizer,
    }
    try:
        trainer = Seq2SeqTrainer(**trainer_kwargs)
    except TypeError:
        trainer_kwargs["tokenizer"] = trainer_kwargs.pop("processing_class")
        trainer = Seq2SeqTrainer(**trainer_kwargs)

    trainer.train()
    final_dir = output_dir / "final_model"
    model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)
    return final_dir


def predict_byt5(train_records, test_df, lang, variant, model_dir, args):
    try:
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("ByT5 inference requires torch and transformers. Install requirements-adaptive.txt.") from exc

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()

    restoration_map = build_adaptive_restoration_map(train_records, lang, variant)
    candidates = build_changed_candidate_views(train_records, lang, variant)

    def predict_token(raw_tokens, index):
        raw_token = raw_tokens[index]
        raw_view = adaptive_transform(raw_token, lang, variant)
        allowed = raw_view in candidates or raw_token in candidates
        if args.changed_only and not allowed:
            return raw_token
        source = (
            make_sentinel_input(raw_tokens, index, lang, variant)
            if args.use_context
            else raw_view
        )
        batch = tokenizer(source, return_tensors="pt", max_length=args.max_length, truncation=True).to(device)
        with torch.no_grad():
            output_ids = model.generate(**batch, max_length=args.target_max_length)
        pred_view = tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()
        pred_token = restore_prediction(pred_view, raw_token, lang, variant, restoration_map)
        return conservative_filter(raw_token, pred_token, lang, args.changed_only, allowed)

    def predict_row(row):
        if row["lang"] != lang:
            return list(row["raw"])
        return [predict_token(row["raw"], index) for index in range(len(row["raw"]))]

    out = test_df.copy()
    out["pred"] = out.apply(predict_row, axis=1)
    return out


def compute_metrics(out_df):
    if "norm" not in out_df.columns:
        return {"baseline_acc_lai": None, "accuracy": None, "ERR": None}
    lai, accuracy, err = evaluate(out_df["raw"].tolist(), out_df["norm"].tolist(), out_df["pred"].tolist())
    return {"baseline_acc_lai": lai, "accuracy": accuracy, "ERR": err}


def write_outputs(out_df, metrics, output_dir, args, notes):
    output_dir.mkdir(parents=True, exist_ok=True)
    pred_path = output_dir / "predictions.json"
    metrics_path = output_dir / "metrics.json"
    summary_path = output_dir / "summary.csv"

    out_df.to_json(pred_path, orient="records", force_ascii=False)
    metrics_payload = {
        "lang": args.lang,
        "variant": args.variant,
        "model": args.model,
        "dataset": args.dataset,
        "eval_dev": args.eval_dev,
        "changed_only": args.changed_only,
        "use_context": args.use_context,
        "output_path": str(pred_path),
        "notes": notes,
        **metrics,
    }
    metrics_path.write_text(json.dumps(metrics_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    row = {
        "lang": args.lang,
        "variant": args.variant,
        "model": args.model,
        "baseline_acc_lai": metrics.get("baseline_acc_lai"),
        "accuracy": metrics.get("accuracy"),
        "ERR": metrics.get("ERR"),
        "output_path": str(pred_path),
        "notes": notes,
    }
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        writer.writerow(row)

    if not args.no_zip:
        zip_files_flat(str(output_dir), f"{output_dir}.zip")
    return pred_path, metrics_path, summary_path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run language-adaptive MFR/ByT5 lexical-normalization experiments."
    )
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--lang", required=True)
    parser.add_argument("--variant", choices=("native", "decompose", "latin", "safe"), default="native")
    parser.add_argument("--model", choices=("mfr", "byt5"), default="mfr")
    parser.add_argument("--train-byt5", action="store_true")
    parser.add_argument("--eval-dev", action="store_true")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--model-dir", default=None)
    parser.add_argument("--base-model", default="google/byt5-small")
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=96)
    parser.add_argument("--target-max-length", type=int, default=32)
    parser.add_argument("--max-train-examples", type=int, default=0)
    parser.add_argument("--max-eval-examples", type=int, default=0)
    parser.add_argument("--changed-only", action="store_true", default=True)
    parser.add_argument("--all-tokens", dest="changed_only", action="store_false")
    parser.add_argument("--use-context", action="store_true", default=True)
    parser.add_argument("--token-only", dest="use_context", action="store_false")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--no-zip", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = Path(args.output_dir or f"results/adaptive_byt5/{args.lang}_{args.variant}_{args.model}")

    data = load_dataset(args.dataset)
    train_records = [record for record in data["train"] if record.get("lang") == args.lang]
    val_records = [record for record in data["validation"] if record.get("lang") == args.lang]
    if not train_records:
        raise ValueError(f"No training records found for language {args.lang!r}.")

    if args.eval_dev:
        prediction_train_records = train_records
        eval_records = limit_records_by_token_budget(val_records, args.max_eval_examples)
        eval_df = pd.DataFrame(eval_records)
    else:
        prediction_train_records = [
            record for record in concatenate_datasets([data["train"], data["validation"]])
            if record.get("lang") == args.lang
        ]
        eval_df = pd.DataFrame([record for record in data["test"] if record.get("lang") == args.lang])

    notes = []
    if args.lang not in NONLATIN_LANGS and args.variant not in {"native", "safe"}:
        notes.append("Latin-script language: non-native variant treated as NFC-safe text.")
    if args.changed_only:
        notes.append("Conservative changed-token filtering enabled.")

    model_dir = args.model_dir
    if args.model == "byt5" and args.train_byt5:
        model_dir = str(train_byt5(train_records, val_records, args.lang, args.variant, output_dir / "model", args))
        notes.append(f"Trained ByT5 from {args.base_model}.")

    if args.model == "mfr":
        out_df = predict_mfr(prediction_train_records, eval_df, args.lang, args.variant, args.changed_only)
    else:
        if not model_dir:
            raise ValueError("--model-dir is required for --model byt5 unless --train-byt5 is set.")
        out_df = predict_byt5(prediction_train_records, eval_df, args.lang, args.variant, model_dir, args)

    metrics = compute_metrics(out_df) if args.eval_dev else {"baseline_acc_lai": None, "accuracy": None, "ERR": None}
    pred_path, metrics_path, summary_path = write_outputs(out_df, metrics, output_dir, args, " ".join(notes))
    print(f"Wrote predictions: {pred_path}")
    print(f"Wrote metrics: {metrics_path}")
    print(f"Wrote summary: {summary_path}")


if __name__ == "__main__":
    main()
