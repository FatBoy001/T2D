"""Score Mermaid label translations with MetricX-24 and COMETKiwi.

For MetricX, add the root of https://github.com/google-research/metricx to
PYTHONPATH and install PyTorch, transformers==4.30.2, sentencepiece, and
accelerate==0.34.2 in a separate environment. For COMETKiwi, also install
unbabel-comet==2.2.7 and setuptools<81, then sign in to Hugging Face with
access to the checkpoint or pass a local --comet-checkpoint.
"""

import argparse
import csv
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile


DEFAULT_INPUT = Path(__file__).with_name("mermaid_translations.json")
TEXT_COLUMNS = ("file", "source", "translation")
COLUMNS = (*TEXT_COLUMNS, "MetricX", "COMETKiwi")
METRICX_MODEL = "google/metricx-24-hybrid-xxl-v2p6"
COMET_MODEL = "Unbabel/wmt23-cometkiwi-da-xxl"


def read_rows(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["version"] != 1:
        raise ValueError(f"Unsupported Mermaid translation JSON version in {path}")
    return [
        {
            "file": diagram["file"],
            "source": label["source"],
            "translation": label["translation"],
            "MetricX": "",
            "COMETKiwi": "",
        }
        for diagram in data["diagrams"]
        for label in diagram["texts"]
    ]


def restore_scores(path, rows):
    if not path.exists():
        return
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != list(COLUMNS):
            raise ValueError(f"Unexpected columns in {path}. Choose a different --output.")
        previous = list(reader)
    if len(previous) != len(rows) or any(
        old.get(column) != new[column]
        for old, new in zip(previous, rows)
        for column in TEXT_COLUMNS
    ):
        raise ValueError(f"Existing rows in {path} differ from the input. Choose a different --output.")
    for old, new in zip(previous, rows):
        for column in ("MetricX", "COMETKiwi"):
            if old[column] != "":
                score = float(old[column])
                if not math.isfinite(score):
                    raise ValueError(f"Invalid {column} score in {path}: {old[column]}")
                new[column] = score


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8-sig", newline="", dir=path.parent, delete=False
    ) as stream:
        temporary_path = Path(stream.name)
        try:
            writer = csv.DictWriter(stream, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
            stream.close()
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)


def score_metricx(rows, batch_size, bfloat16):
    import torch
    from metricx24.models import MT5ForRegression
    from transformers import AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_id = f"{METRICX_MODEL}-bfloat16" if bfloat16 else METRICX_MODEL
    tokenizer = AutoTokenizer.from_pretrained("google/mt5-xl", use_fast=False)
    model = MT5ForRegression.from_pretrained(
        model_id, torch_dtype="auto", low_cpu_mem_usage=True
    )
    model.to(device).eval()
    # Match Google's QE input format, including removal of the final EOS.
    inputs = tokenizer(
        [f"source: {row['source']} candidate: {row['translation']}" for row in rows],
        max_length=1536,
        truncation=True,
    )["input_ids"]
    order = sorted(range(len(inputs)), key=lambda index: len(inputs[index]))
    scores = [0.0] * len(inputs)
    with torch.inference_mode():
        for start in range(0, len(order), batch_size):
            indices = order[start : start + batch_size]
            batch = tokenizer.pad(
                {"input_ids": [inputs[index][:-1] for index in indices]},
                padding=True,
                return_tensors="pt",
            ).to(device)
            predictions = model(**batch, use_cache=False).predictions.tolist()
            for index, score in zip(indices, predictions, strict=True):
                scores[index] = score
            completed = start + len(indices)
            if completed == len(inputs) or (start // batch_size + 1) % 16 == 0:
                print(f"MetricX: {completed}/{len(inputs)}", flush=True)
    return scores


def score_cometkiwi(rows, batch_size, checkpoint):
    import torch
    from comet import load_from_checkpoint
    from huggingface_hub import snapshot_download

    if checkpoint is None:
        model_dir = Path(
            snapshot_download(
                COMET_MODEL, allow_patterns=["hparams.yaml", "checkpoints/model.ckpt"]
            )
        )
        checkpoint = model_dir / "checkpoints" / "model.ckpt"
    model = load_from_checkpoint(str(checkpoint))
    samples = [{"src": row["source"], "mt": row["translation"]} for row in rows]
    return model.predict(
        samples, batch_size=batch_size, gpus=int(torch.cuda.is_available())
    ).scores


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument(
        "--output", type=Path, help="Defaults to mermaid_translation_scores.csv next to the input."
    )
    parser.add_argument("--metric", choices=("both", "metricx", "cometkiwi"), default="both")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--metricx-bfloat16", action="store_true", help="Use Google's bfloat16 XXL checkpoint."
    )
    parser.add_argument(
        "--comet-checkpoint", type=Path, help="Local COMETKiwi-XXL checkpoints/model.ckpt path."
    )
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    output = args.output or args.input.with_name("mermaid_translation_scores.csv")
    if output.resolve() == args.input.resolve():
        parser.error("--input and --output must be different files")

    rows = read_rows(args.input)
    if not rows:
        parser.error("the input contains no translations to score")
    restore_scores(output, rows)
    print(f"Loaded {len(rows)} label translations.", flush=True)
    for column, option in (("MetricX", "metricx"), ("COMETKiwi", "cometkiwi")):
        if args.metric not in ("both", option):
            continue
        pending = [row for row in rows if row[column] == ""]
        if not pending:
            continue
        print(f"Scoring {len(pending)} translations with {column}.", flush=True)
        if option == "metricx":
            scores = score_metricx(pending, args.batch_size, args.metricx_bfloat16)
        else:
            scores = score_cometkiwi(pending, args.batch_size, args.comet_checkpoint)
        if len(scores) != len(pending) or not all(math.isfinite(score) for score in scores):
            raise ValueError(f"{column} returned an invalid batch of scores")
        for row, score in zip(pending, scores):
            row[column] = score
        write_csv(output, rows)
        print(f"Saved {len(scores)} {column} scores to {output}", flush=True)


if __name__ == "__main__":
    main()
