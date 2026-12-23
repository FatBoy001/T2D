"""Generate Mermaid for FlowBench using the Muse Glimmer chat API."""

import argparse
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack
import csv
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from app.main import load_rows, positive_int


DEFAULT_BASE_URLS = [f"http://127.0.0.1:{port}/v1" for port in range(8000, 8004)]
SYSTEM_PROMPT = """You are a process planner. As an external party, you have access only to the information provided by the user. Your task is to create a Mermaid flowchart based on that information.
- Use only the information explicitly provided by the user.
- Do not infer, assume, or introduce any additional steps.
- Keep the flowchart concise and easy to understand.
- Output only a Mermaid code block enclosed in Markdown code fences with the `mermaid` language identifier."""


def generate(client, model: str, prompt: str, max_tokens: int):
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        temperature=0,
        reasoning_effort="low",
        max_tokens=max_tokens,
        stop=["<END>"],
    )
    if not response.choices:
        raise ValueError("No choices returned by the model.")
    choice = response.choices[0]
    if choice.finish_reason != "stop":
        raise ValueError(f"Generation ended with finish_reason={choice.finish_reason}.")
    result = (choice.message.content or "").strip()
    if not result:
        raise ValueError("Empty model output.")
    return result


def parallel_results(rows, clients, model: str, max_tokens: int, requests_per_endpoint: int):
    """Assign rows to available request slots and yield results as they finish."""
    from openai import APIConnectionError, APIError

    remaining = deque(enumerate(rows))
    available = deque(range(len(clients))) * min(len(rows), requests_per_endpoint)
    unavailable = set()
    pending = {}

    with ThreadPoolExecutor(max_workers=min(len(rows), len(available))) as executor:
        while pending or (remaining and available):
            while remaining and available:
                position, row = remaining.popleft()
                endpoint = available.popleft()
                started = perf_counter()
                future = executor.submit(generate, clients[endpoint], model, row["user"], max_tokens)
                pending[future] = (position, row, endpoint, started)

            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                position, row, endpoint, started = pending.pop(future)
                url = clients[endpoint].base_url
                index = row["index"]
                try:
                    result = future.result()
                except APIConnectionError as exc:
                    if endpoint not in unavailable:
                        unavailable.add(endpoint)
                        available = deque(slot for slot in available if slot != endpoint)
                        print(f"Endpoint unavailable: {url} (index={index}): {exc}", file=sys.stderr, flush=True)
                    remaining.appendleft((position, row))
                    continue
                except (APIError, ValueError) as exc:
                    print(
                        f"Generation failed for index={index} at {url}: {exc}",
                        file=sys.stderr, flush=True,
                    )
                    result = None
                if endpoint not in unavailable:
                    available.append(endpoint)
                if result is not None:
                    elapsed = perf_counter() - started
                    print(f"[{position + 1}/{len(rows)}] index={index} via {url} in {elapsed:.2f}s", flush=True)
                yield position, result

    if remaining:
        print(f"No reachable endpoints for {len(remaining)} remaining records.", file=sys.stderr, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, default=ROOT / "dataset/rawdata/FlowBenchCleanData/Data.jsonl",
        help="FlowBench JSONL (id/text) or CSV (index/user).",
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "app/result/flowbench/muse_api.csv",
        help="CSV destination for index and model_output.",
    )
    parser.add_argument("--limit", type=positive_int, help="Run only the first N records.")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing output CSV.")
    parser.add_argument(
        "--base-url", action="append", metavar="URL",
        help="API base URL. Repeat for multiple endpoints (default: localhost ports 8000–8003).",
    )
    parser.add_argument(
        "--requests-per-endpoint", type=positive_int, default=2, metavar="N",
        help="Maximum concurrent requests per endpoint (default: 2).",
    )
    parser.add_argument("--model-id", default="meta-models/Muse-Glimmer-1.5-30B")
    parser.add_argument("--max-new-tokens", type=positive_int, default=4096)
    args = parser.parse_args()
    base_urls = list(dict.fromkeys(url.rstrip("/") for url in (args.base_url or DEFAULT_BASE_URLS)))

    try:
        if args.output.resolve() == args.input.resolve() or (
            args.output.exists() and args.input.exists() and args.output.samefile(args.input)
        ):
            parser.error("Input and output must be different files.")
        rows = load_rows(args.input, args.limit, structured=True)
        args.output.parent.mkdir(parents=True, exist_ok=True)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    try:
        from openai import OpenAI
    except ImportError:
        parser.error("Install the OpenAI Python client in this environment (pip install openai).")

    try:
        with args.output.open(
            "w" if args.overwrite else "x", encoding="utf-8-sig", newline=""
        ) as destination, ExitStack() as stack:
            clients = [stack.enter_context(OpenAI(base_url=url, api_key="EMPTY")) for url in base_urls]
            writer = csv.DictWriter(destination, fieldnames=["index", "model_output"])
            writer.writeheader()
            destination.flush()
            buffered = {}
            next_position = 0
            saved = 0
            max_in_flight = min(len(rows), len(clients) * args.requests_per_endpoint)
            print(f"Processing {len(rows)} rows across {len(clients)} endpoints (up to {max_in_flight} in flight).", flush=True)
            started = perf_counter()
            for position, result in parallel_results(
                rows, clients, args.model_id, args.max_new_tokens, args.requests_per_endpoint
            ):
                buffered[position] = result
                while next_position in buffered:
                    result = buffered.pop(next_position)
                    if result is not None:
                        writer.writerow({"index": rows[next_position]["index"], "model_output": result})
                        saved += 1
                    next_position += 1
                destination.flush()

            for position, result in sorted(buffered.items()):
                if result is not None:
                    writer.writerow({"index": rows[position]["index"], "model_output": result})
                    saved += 1
    except FileExistsError:
        parser.error(f"Output already exists: {args.output}; use --overwrite or choose another --output.")
    except OSError as exc:
        parser.error(str(exc))

    elapsed = perf_counter() - started
    print(f"Saved {saved}/{len(rows)} rows to {args.output} in {elapsed:.2f}s ({saved / elapsed:.2f} rows/s)", flush=True)
    if saved != len(rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
