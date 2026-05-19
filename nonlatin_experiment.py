"""Run non-Latin lexical-normalization experiments.

Examples:
    python nonlatin_experiment.py --lang ko --variant latin --model mfr --eval-dev
    python nonlatin_experiment.py --lang th --variant decompose --model byt5 --train-byt5
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from datasets import concatenate_datasets, load_dataset

from nonlatin_transforms import (
    build_restoration_map,
    restore_tokens,
    transform_text,
    transform_tokens,
)
from utils import counting, evaluate, mfr, zip_files_flat


TARGET_LANGS = ("ko", "th", "ja", "vi")
SENTINEL_START = "<extra_id_0>"
SENTINEL_END = "<extra_id_1>"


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
        for index, (raw, norm) in enumerate(zip(raw_tokens, norm_tokens)):
            target = norm if norm else raw
            if changed_only and raw == target:
                continue
            source = (
                make_sentinel_input(raw_tokens, index, lang, variant)
                if use_context
                else transform_text(raw, lang, variant)
            )
            yield source, transform_text(target, lang, variant)


def transformed_mfr_prediction(train_records, test_df, lang, variant):
    transformed_train = []
    for record in train_records:
        if record.get("lang") != lang:
            continue
        transformed_train.append(
            {
                "raw": transform_tokens(record["raw"], lang, variant),
                "norm": transform_tokens(
                    [norm if norm else raw for raw, norm in zip(record["raw"], record["norm"])],
                    lang,
                    variant,
                ),
            }
        )
    counts = counting(transformed_train)
    restoration_map = build_restoration_map(train_records, lang, variant)

    def predict_row(row):
        if row["lang"] != lang:
            return list(row["raw"])
        raw_view = transform_tokens(row["raw"], lang, variant)
        pred_view = mfr(raw_view, counts)
        return restore_tokens(pred_view, row["raw"], lang, variant, restoration_map)

    out = test_df.copy()
    out["pred"] = out.apply(predict_row, axis=1)
    return out


def byt5_prediction(train_records, test_df, lang, variant, model_dir, max_length=96, generation_max_length=32):
    try:
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "ByT5 inference requires torch and transformers. Install them, or run --model mfr."
        ) from exc

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()
    restoration_map = build_restoration_map(train_records, lang, variant)

    def predict_token(raw_tokens, index):
        source = make_sentinel_input(raw_tokens, index, lang, variant)
        batch = tokenizer(source, return_tensors="pt", max_length=max_length, truncation=True).to(device)
        with torch.no_grad():
            output_ids = model.generate(**batch, max_length=generation_max_length)
        pred_view = tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()
        return restore_tokens([pred_view], [raw_tokens[index]], lang, variant, restoration_map)[0]

    def predict_row(row):
        if row["lang"] != lang:
            return list(row["raw"])
        return [predict_token(row["raw"], index) for index in range(len(row["raw"]))]

    out = test_df.copy()
    out["pred"] = out.apply(predict_row, axis=1)
    return out


def train_byt5(train_records, val_records, lang, variant, output_dir, args):
    try:
        import torch
        from torch.utils.data import Dataset
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, Seq2SeqTrainer, Seq2SeqTrainingArguments
    except ImportError as exc:
        raise RuntimeError("ByT5 training requires torch and transformers.") from exc

    class NormDataset(Dataset):
        def __init__(self, examples, tokenizer, max_length):
            self.examples = list(examples)
            self.tokenizer = tokenizer
            self.max_length = max_length

        def __len__(self):
            return len(self.examples)

        def __getitem__(self, idx):
            source, target = self.examples[idx]
            source_enc = self.tokenizer(
                source,
                max_length=self.max_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            target_enc = self.tokenizer(
                target,
                max_length=args.target_max_length,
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

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.base_model)
    train_examples = list(iter_word_examples(train_records, lang, variant, args.changed_only, args.use_context))
    val_examples = list(iter_word_examples(val_records, lang, variant, args.changed_only, args.use_context))
    if args.max_train_examples:
        train_examples = train_examples[: args.max_train_examples]
    if args.max_eval_examples:
        val_examples = val_examples[: args.max_eval_examples]

    training_kwargs = {
        "output_dir": str(output_dir),
        "num_train_epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": args.batch_size,
        "logging_steps": args.logging_steps,
        "eval_strategy": "epoch",
        "save_strategy": "epoch",
        "predict_with_generate": True,
        "fp16": torch.cuda.is_available() and args.fp16,
    }
    try:
        training_args = Seq2SeqTrainingArguments(**training_kwargs)
    except TypeError:
        training_kwargs["evaluation_strategy"] = training_kwargs.pop("eval_strategy")
        training_args = Seq2SeqTrainingArguments(**training_kwargs)

    trainer_kwargs = {
        "model": model,
        "args": training_args,
        "train_dataset": NormDataset(train_examples, tokenizer, args.max_length),
        "eval_dataset": NormDataset(val_examples, tokenizer, args.max_length),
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


def save_predictions(out_df, output_dir, make_zip=True):
    output_dir.mkdir(parents=True, exist_ok=True)
    pred_path = output_dir / "predictions.json"
    out_df.to_json(pred_path, orient="records", force_ascii=False)
    if make_zip:
        zip_files_flat(str(output_dir), f"{output_dir}.zip")
    return pred_path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="weerayut/multilexnorm2026-dev-pub")
    parser.add_argument("--lang", choices=TARGET_LANGS, required=True)
    parser.add_argument("--variant", choices=("native", "decompose", "latin", "safe"), default="native")
    parser.add_argument("--model", choices=("mfr", "byt5"), default="mfr")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--eval-dev", action="store_true", help="Evaluate on validation instead of predicting test.")
    parser.add_argument("--train-byt5", action="store_true")
    parser.add_argument("--model-dir", default=None)
    parser.add_argument("--base-model", default="google/byt5-small")
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=96)
    parser.add_argument("--target-max-length", type=int, default=32)
    parser.add_argument("--max-train-examples", type=int, default=0)
    parser.add_argument("--max-eval-examples", type=int, default=0)
    parser.add_argument("--logging-steps", type=int, default=100)
    parser.add_argument("--changed-only", action="store_true", default=True)
    parser.add_argument("--all-tokens", dest="changed_only", action="store_false")
    parser.add_argument("--use-context", action="store_true", default=True)
    parser.add_argument("--token-only", dest="use_context", action="store_false")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--no-zip", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    data = load_dataset(args.dataset)
    train_records = list(data["train"])
    val_records = list(data["validation"])
    train_for_prediction = list(concatenate_datasets([data["train"], data["validation"]]))
    split = data["validation"] if args.eval_dev else data["test"]
    test_df = pd.DataFrame(split)

    output_dir = Path(args.output_dir or f"outputs/nonlatin_{args.lang}_{args.variant}_{args.model}")
    model_dir = args.model_dir
    if args.train_byt5:
        model_dir = str(train_byt5(train_records, val_records, args.lang, args.variant, output_dir / "model", args))

    if args.model == "mfr":
        out = transformed_mfr_prediction(train_for_prediction if not args.eval_dev else train_records, test_df, args.lang, args.variant)
    else:
        if not model_dir:
            raise ValueError("--model-dir is required for --model byt5 unless --train-byt5 is set.")
        out = byt5_prediction(train_for_prediction, test_df, args.lang, args.variant, model_dir, args.max_length)

    if args.eval_dev:
        print(f"\n=== {args.lang} / {args.variant} / {args.model} validation ERR ===")
        evaluate(out["raw"].tolist(), out["norm"].tolist(), out["pred"].tolist())

    pred_path = save_predictions(out, output_dir, make_zip=not args.no_zip)
    print(f"Wrote {pred_path}")


if __name__ == "__main__":
    main()
