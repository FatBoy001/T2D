"""Run Muse Glimmer (local vLLM) or OmniDiagram on FlowBench JSONL / CSV.

Example: .venv/bin/python -m app.main --limit 1
"""

import argparse
import atexit
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import ExitStack
import csv
import json
import logging
import multiprocessing
from pathlib import Path
import sys

# Also support running `python app/main.py` from the repository root.
ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

logger = logging.getLogger(__name__)
_worker_model = None


def init_worker(device, model_id):
    """Each spawned process owns one model on one GPU."""
    global _worker_model
    import torch
    from app.omnidiagram.config import OmniDiagramConfig
    from app.omnidiagram.model import OmniDiagram

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(processName)s %(levelname)s %(message)s")
    torch.set_num_threads(1)
    config = OmniDiagramConfig(device=device)
    if model_id:
        config.model_id = model_id
    _worker_model = OmniDiagram(config)
    _worker_model.load()
    atexit.register(_worker_model.close)


def generate_row(row, max_new_tokens):
    logger.info("device=%s | index=%s", _worker_model.config.device, row["index"])
    result = _worker_model.generate(row["user"], max_new_tokens=max_new_tokens)
    return {"index": row["index"], "model_output": result}


def parallel_results(rows, devices, model_id, max_new_tokens):
    """Keep one request per GPU in flight, yielding in completion order."""
    remaining = iter(rows)
    with ExitStack() as stack:
        pending = {}
        for device in devices[:len(rows)]:
            executor = stack.enter_context(ProcessPoolExecutor(
                max_workers=1,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=init_worker,
                initargs=(device, model_id),
            ))
            future = executor.submit(generate_row, next(remaining), max_new_tokens)
            pending[future] = executor
        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                executor = pending.pop(future)
                yield future.result()
                row = next(remaining, None)
                if row is not None:
                    pending[executor.submit(generate_row, row, max_new_tokens)] = executor


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def load_rows(path: Path, limit: int | None = None, *, structured: bool = False) -> list[dict[str, str]]:
    """Normalize FlowBench JSONL or legacy index/user CSV for inference."""
    rows = []
    with path.open(encoding="utf-8-sig", newline="") as source:
        if path.suffix.lower() == ".jsonl":
            for line_number, line in enumerate(source, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON at line {line_number}: {exc.msg}") from exc
                if not isinstance(record, dict) or any(
                    not isinstance(record.get(key), str) or not record[key].strip()
                    for key in ("id", "text")
                ):
                    raise ValueError(f"JSONL line {line_number} must contain non-empty id and text strings.")
                rows.append({
                    "index": record["id"],
                    "user": record['text'] if structured else (
                        f"{record['text']}\n\n"
                        "Generate Mermaid flowchart code based on the description above. "
                        "Use English labels and return only the Mermaid code."
                    ),
                })
                if limit is not None and len(rows) >= limit:
                    break
        elif path.suffix.lower() == ".csv":
            reader = csv.DictReader(source)
            if not {"index", "user"}.issubset(reader.fieldnames or []):
                raise ValueError("Input CSV must contain index and user columns.")
            for row in reader:
                if not row.get("index") or not (row.get("user") or "").strip():
                    raise ValueError(f"Missing index or user at CSV record {len(rows) + 1}.")
                rows.append({"index": row["index"], "user": row["user"]})
                if limit is not None and len(rows) >= limit:
                    break
        else:
            raise ValueError("Input must be a .jsonl or .csv file.")
    if not rows:
        raise ValueError("Input contains no data rows.")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path,
        default=ROOT / "dataset/rawdata/FlowBenchCleanData/Data.jsonl",
        help="FlowBench JSONL (id/text) or legacy CSV (index/user).",
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "app/result/flowbench/output.csv",
        help="Output CSV (use --overwrite to replace an existing file).",
    )
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing output CSV.")
    parser.add_argument("--limit", type=positive_int, help="Run only the first N rows.")
    parser.add_argument("--backend", choices=("museglimmer", "omnidiagram"), default="museglimmer")
    parser.add_argument("--tensor-parallel-size", type=positive_int, default=1, help="Muse Glimmer: split the model across N visible GPUs.")
    parser.add_argument("--max-model-len", type=positive_int, default=16384)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--tokenizer", help="Muse Glimmer tokenizer ID or local path.")
    parser.add_argument("--hf-config-path", help="Muse Glimmer model config ID or local path.")
    parser.add_argument("--gguf-filename", help="GGUF filename when downloading from a repository.")
    parser.add_argument("--enforce-eager", action="store_true", help="Disable vLLM CUDA graph capture.")
    device_group = parser.add_mutually_exclusive_group()
    device_group.add_argument("--device", help="Device, e.g. xpu, cuda:0, or cpu; default: auto.")
    device_group.add_argument("--devices", nargs="+", help="Parallel GPUs, e.g. cuda:2 cuda:3 cuda:4 cuda:5. CSV rows are written in completion order.")
    parser.add_argument("--model-id", help="Hugging Face model ID or local model/GGUF path.")
    parser.add_argument("--max-new-tokens", type=positive_int, help="Default: 4096 for Muse Glimmer, 2048 for OmniDiagram.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.max_new_tokens is None:
        args.max_new_tokens = 8192 if args.backend == "museglimmer" else 2048
    if args.backend == "museglimmer" and args.devices:
        parser.error("For Muse Glimmer use CUDA_VISIBLE_DEVICES and --tensor-parallel-size; --devices runs separate OmniDiagram instances.")

    if args.output.resolve() == args.input.resolve() or (
        args.output.exists() and args.input.exists() and args.output.samefile(args.input)
    ):
        parser.error("Input and output must be different files.")
    if args.output.exists() and not args.overwrite:
        parser.error(f"Output already exists: {args.output}; use --overwrite or choose another --output.")

    try:
        rows = load_rows(args.input, args.limit, structured=args.backend == "museglimmer")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    if args.backend == "museglimmer":
        from app.museglimmer import MuseGlimmer, MuseGlimmerConfig, json_to_mermaid

        try:
            config = MuseGlimmerConfig(
                device=args.device or "cuda",
                tensor_parallel_size=args.tensor_parallel_size,
                max_model_len=args.max_model_len,
                max_new_tokens=args.max_new_tokens,
                gpu_memory_utilization=args.gpu_memory_utilization,
                tokenizer=args.tokenizer,
                hf_config_path=args.hf_config_path,
                enforce_eager=args.enforce_eager,
            )
        except ValueError as exc:
            parser.error(str(exc))
        if args.gguf_filename:
            config.gguf_filename = args.gguf_filename
        if args.model_id:
            config.model_id = args.model_id
        with MuseGlimmer(config) as model:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("w" if args.overwrite else "x", encoding="utf-8-sig", newline="") as destination:
                writer = csv.DictWriter(destination, fieldnames=["index", "model_output", "structured_output"])
                writer.writeheader()
                destination.flush()
                for position, row in enumerate(rows, start=1):
                    logger.info("[%d/%d] index=%s", position, len(rows), row["index"])
                    try:
                        data = model.generate(row["user"], max_new_tokens=args.max_new_tokens)
                        mermaid = json_to_mermaid(data)
                    except (RuntimeError, ValueError) as exc:
                        raise RuntimeError(f"Generation failed for index={row['index']}: {exc}") from exc
                    writer.writerow({
                        "index": row["index"],
                        "model_output": mermaid,
                        "structured_output": json.dumps(data, ensure_ascii=False),
                    })
                    destination.flush()
        logger.info("Saved %d rows to %s", len(rows), args.output)
        return

    import torch
    from app.omnidiagram.config import OmniDiagramConfig
    from app.omnidiagram.model import OmniDiagram

    if args.devices:
        devices = []
        for name in args.devices:
            try:
                selected = torch.device(name)
            except (RuntimeError, ValueError):
                parser.error(f"Invalid GPU device: {name}")
            if selected.type not in ("cuda", "xpu") or selected.index is None:
                parser.error("--devices requires explicit GPU indexes, e.g. cuda:2 cuda:3.")
            if selected.index >= getattr(torch, selected.type).device_count():
                parser.error(f"GPU is unavailable: {name}")
            devices.append(str(selected))
        if len(devices) != len(set(devices)):
            parser.error("--devices must not contain duplicate GPUs.")
        logger.info("Parallel devices: %s | rows: %d", devices, len(rows))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w" if args.overwrite else "x", encoding="utf-8-sig", newline="") as destination:
            writer = csv.DictWriter(destination, fieldnames=["index", "model_output"])
            writer.writeheader()
            destination.flush()
            for position, result in enumerate(parallel_results(rows, devices, args.model_id, args.max_new_tokens), start=1):
                writer.writerow(result)
                destination.flush()
                logger.info("[%d/%d] Saved index=%s", position, len(rows), result["index"])
        logger.info("Saved %d rows to %s", len(rows), args.output)
        return

    device = args.device or (
        "xpu" if torch.xpu.is_available()
        else "cuda" if torch.cuda.is_available()
        else "cpu"
    )
    config = OmniDiagramConfig(device=device)
    if device.startswith("cpu"):
        config.dtype = torch.float32
    if args.model_id:
        config.model_id = args.model_id
    logger.info("Model: %s | device: %s | rows: %d", config.model_id, device, len(rows))

    with OmniDiagram(config) as model:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w" if args.overwrite else "x", encoding="utf-8-sig", newline="") as destination:
            writer = csv.DictWriter(destination, fieldnames=["index", "model_output"])
            writer.writeheader()
            destination.flush()
            for position, row in enumerate(rows, start=1):
                logger.info("[%d/%d] index=%s", position, len(rows), row["index"])
                result = model.generate(row["user"], max_new_tokens=args.max_new_tokens)
                writer.writerow({"index": row["index"], "model_output": result})
                destination.flush()
    logger.info("Saved %d rows to %s", len(rows), args.output)


if __name__ == "__main__":
    main()
