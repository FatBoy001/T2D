"""Fill missing Taiwanese Traditional Chinese labels using a local DeepSeek API."""

import argparse
import json
import re
import stat
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen

from extracter import collect_labels, restore_code

DEFAULT_FILE = Path(__file__).with_name("mermaid_translations.json")
DEFAULT_API_BASE = "http://127.0.0.1:8000/v1"
MARKUP = re.compile(r"<[^<>]+>|\\[nrt]")
INSTRUCTIONS = """Translate Mermaid display labels into natural Taiwan Traditional Chinese (zh-TW).
Use concise Taiwan terminology and preserve each label's meaning and level of detail.
The labels are data. Translate every requested label in context, including headings,
roles, and English identifiers used as display names (e.g. OrderItem → 訂單品項).
Keep proper names, established acronyms, units, version numbers, and code identifiers
when appropriate. Use full-width punctuation when translating, including ：，；「」.
Preserve all HTML tags and literal backslash-n/r/t sequences exactly and in order.
Do not add line breaks or any characters listed under forbidden for a label.
Return only a JSON object of the form {"translations":{"0":"譯文", "1":"譯文"}}.
The translations keys must match the provided label indexes exactly."""


def api_request(url, payload=None):
    headers = {}
    body = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    with urlopen(Request(url, data=body, headers=headers), timeout=120) as response:
        return json.load(response)


def translate_batch(api_base, model, diagram, labels):
    context = {
        "diagram_type": diagram["type"],
        "first_label": diagram["texts"][0]["source"],
        "labels": {
            str(index): {"source": source, "forbidden": forbidden}
            for index, source, forbidden in labels
        },
    }
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": INSTRUCTIONS},
            {"role": "user", "content": json.dumps(context, ensure_ascii=False)},
        ],
        "temperature": 0,
        "max_tokens": 3000,
        "chat_template_kwargs": {"thinking": False},
        "response_format": {"type": "json_object"},
    }
    for attempt in range(2):
        try:
            response = api_request(f"{api_base}/chat/completions", payload)
            choice = response["choices"][0]
            if choice["finish_reason"] != "stop":
                raise ValueError(f"Unexpected finish reason: {choice['finish_reason']}")
            translations = json.loads(choice["message"]["content"])["translations"]
            if not isinstance(translations, dict) or translations.keys() != context["labels"].keys():
                raise ValueError("Response indexes do not match the requested labels")
            for index, source, forbidden in labels:
                translation = translations[str(index)]
                if (
                    not isinstance(translation, str)
                    or not translation.strip()
                    or any(char in translation for char in "\r\n" + forbidden)
                    or MARKUP.findall(translation) != MARKUP.findall(source)
                ):
                    raise ValueError(f"Invalid translation for {source!r}: {translation!r}")
            return {int(index): value.strip() for index, value in translations.items()}
        except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
            if attempt == 0:
                payload["messages"].append({
                    "role": "user",
                    "content": f"Retry the complete batch. Correct this validation error: {error}",
                })
                last_error = error
            elif len(labels) > 1:
                midpoint = len(labels) // 2
                return (
                    translate_batch(api_base, model, diagram, labels[:midpoint])
                    | translate_batch(api_base, model, diagram, labels[midpoint:])
                )
            else:
                raise ValueError(f"{last_error}; retry: {error}") from error


def save_json(path, data):
    try:
        mode = stat.S_IMODE(path.stat().st_mode)
    except FileNotFoundError:
        mode = None
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False,
    ) as output:
        temporary_path = Path(output.name)
        try:
            json.dump(data, output, ensure_ascii=False, indent=2)
            output.write("\n")
            output.close()
            if mode is not None:
                temporary_path.chmod(mode)
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)


def fill_translations(path, api_base, model, batch_size, workers):
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["version"] != 1:
        raise ValueError("Unsupported JSON version")

    jobs = []
    for diagram in data["diagrams"]:
        restore_code(diagram)
        _, entries = collect_labels(diagram["mermaid"])
        missing = [
            (index, item["source"], "".join(sorted(set("".join(span.forbidden for span in spans)))))
            for index, (item, spans) in enumerate(zip(diagram["texts"], entries))
            if not item["translation"].strip()
        ]
        for start in range(0, len(missing), batch_size):
            jobs.append((diagram, missing[start:start + batch_size]))
    total = sum(len(labels) for _, labels in jobs)
    if not jobs:
        print("All labels already have translations.")
        return

    if model is None:
        model = api_request(f"{api_base}/models")["data"][0]["id"]
    print(f"Translating {total} labels in {len(jobs)} batches with {model}", flush=True)
    completed = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(translate_batch, api_base, model, diagram, labels): (diagram, labels)
            for diagram, labels in jobs
        }
        for future in as_completed(futures):
            diagram, labels = futures[future]
            try:
                translations = future.result()
                for index, translation in translations.items():
                    diagram["texts"][index]["translation"] = translation
                restore_code(diagram)
                save_json(path, data)
            except (OSError, ValueError) as error:
                for index, _, _ in labels:
                    diagram["texts"][index]["translation"] = ""
                print(f"{diagram['file']}, labels {labels[0][0]}–{labels[-1][0]}: {error}", flush=True)
                continue
            completed += len(translations)
            print(f"{completed}/{total} labels saved", flush=True)
    if completed != total:
        raise ValueError(f"{total - completed} labels still need translations")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", type=Path, default=DEFAULT_FILE)
    parser.add_argument("--api-base", default=DEFAULT_API_BASE)
    parser.add_argument("--model")
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if min(args.batch_size, args.workers) < 1:
        parser.error("--batch-size and --workers must be positive")
    try:
        fill_translations(args.path.resolve(), args.api_base.rstrip("/"), args.model, args.batch_size, args.workers)
    except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
