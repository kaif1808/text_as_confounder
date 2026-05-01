#!/usr/bin/env python3
import argparse
import os
from pathlib import Path

import pandas as pd
import torch
from dotenv import load_dotenv
from tqdm.auto import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer


MODEL_NAME = "brjoey/CBSI-CentralBank-BERT"
CBSI_MODEL_NAME = "brjoey/CBSI-CentralBank-BERT"
CBSI_LABEL_MAP = {
    0: "neutral",
    1: "dovish",
    2: "hawkish",
}


def clean_text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and pd.isna(value):
        return ""
    return str(value).strip()


def batched(items: list[str], batch_size: int):
    for idx in range(0, len(items), batch_size):
        yield idx, items[idx : idx + batch_size]


def total_batches(total_items: int, batch_size: int) -> int:
    if total_items == 0:
        return 0
    return (total_items + batch_size - 1) // batch_size


def split_text_segments(text: str, segments_per_doc: int) -> list[str]:
    cleaned = clean_text(text)
    if not cleaned:
        return [""]
    if segments_per_doc <= 1:
        return [cleaned]

    size = max(1, len(cleaned) // segments_per_doc)
    segments: list[str] = []
    for i in range(segments_per_doc):
        start = i * size
        end = len(cleaned) if i == segments_per_doc - 1 else (i + 1) * size
        segment = cleaned[start:end].strip()
        if segment:
            segments.append(segment)

    return segments if segments else [cleaned]


def normalize_label(model_name: str, model_label: str, pred_id: int) -> str:
    if model_name == CBSI_MODEL_NAME:
        return CBSI_LABEL_MAP.get(pred_id, model_label)
    return model_label


def select_device(device_arg: str) -> torch.device:
    if device_arg == "cpu":
        return torch.device("cpu")
    if device_arg == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available.")
        return torch.device("cuda")
    if device_arg == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS requested but not available.")
        return torch.device("mps")

    # auto: prefer Apple Silicon MPS, then CUDA, then CPU.
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run finance sentiment over CSV text column.")
    parser.add_argument("--input", default="CBS_dataset_v1.0.csv", help="Input CSV path.")
    parser.add_argument(
        "--output",
        default="CBS_dataset_v1.0_with_sentiment.csv",
        help="Output CSV path.",
    )
    parser.add_argument("--text-col", default="text", help="Text column name.")
    parser.add_argument("--batch-size", type=int, default=8, help="Inference batch size.")
    parser.add_argument(
        "--max-length",
        type=int,
        default=512,
        help="Tokenizer max_length for truncation.",
    )
    parser.add_argument(
        "--model-name",
        default=MODEL_NAME,
        help="Hugging Face model name for sequence classification.",
    )
    parser.add_argument(
        "--segments-per-doc",
        type=int,
        default=3,
        help="Number of equally spaced text segments to score per row and average.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional number of rows to process for a quick run.",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable batch progress bar output.",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "mps", "cuda", "cpu"],
        default="auto",
        help="Execution device. 'auto' prefers mps on Apple Silicon, then cuda, then cpu.",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    env_path = Path(".env")

    # Auto-load local secrets/config when running from project root.
    load_dotenv(dotenv_path=env_path, override=False)
    hf_token = os.getenv("HF_TOKEN")

    if not input_path.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_path}")

    df = pd.read_csv(input_path)
    if args.text_col not in df.columns:
        raise ValueError(f"Column '{args.text_col}' not found in CSV columns: {list(df.columns)}")

    if args.limit is not None:
        df = df.head(args.limit).copy()

    if args.batch_size <= 0:
        raise ValueError("--batch-size must be greater than 0.")
    if args.segments_per_doc <= 0:
        raise ValueError("--segments-per-doc must be greater than 0.")

    texts = [clean_text(v) for v in df[args.text_col].tolist()]

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, token=hf_token)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, token=hf_token)
    model.eval()

    device = select_device(args.device)
    model.to(device)
    print(f"Using device: {device}")

    labels: list[str] = []
    confidences: list[float] = []
    batch_iter = batched(texts, args.batch_size)
    if not args.no_progress:
        batch_iter = tqdm(
            batch_iter,
            total=total_batches(len(texts), args.batch_size),
            desc="Sentiment batches",
            unit="batch",
        )

    with torch.no_grad():
        for _, batch in batch_iter:
            segments: list[str] = []
            segment_owner: list[int] = []
            for row_idx, text in enumerate(batch):
                for segment in split_text_segments(text, args.segments_per_doc):
                    segments.append(segment)
                    segment_owner.append(row_idx)

            encoded = tokenizer(
                segments,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=args.max_length,
            )
            encoded = {k: v.to(device) for k, v in encoded.items()}
            logits = model(**encoded).logits
            probs = torch.softmax(logits, dim=-1).cpu()

            num_labels = probs.shape[1]
            aggregate = torch.zeros((len(batch), num_labels), dtype=torch.float32)
            counts = torch.zeros(len(batch), dtype=torch.float32)
            for seg_idx, owner in enumerate(segment_owner):
                aggregate[owner] += probs[seg_idx]
                counts[owner] += 1.0

            counts = counts.unsqueeze(1).clamp_min(1.0)
            avg_probs = aggregate / counts
            pred_ids = avg_probs.argmax(dim=-1).tolist()
            max_probs = avg_probs.max(dim=-1).values.tolist()

            for pred_id, conf in zip(pred_ids, max_probs):
                raw_label = model.config.id2label.get(pred_id, str(pred_id))
                label = normalize_label(args.model_name, raw_label, pred_id)
                labels.append(label)
                confidences.append(float(conf))

    df["sentiment_label"] = labels
    df["sentiment_confidence"] = confidences
    df.to_csv(output_path, index=False)

    print(f"Processed {len(df)} rows.")
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
