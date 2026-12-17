"""Export Mermaid labels from the test Parquet and restore .mmd files from JSON."""

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path

DEFAULT_SOURCE = (
    Path(__file__).resolve().parents[1]
    / "rawdata/test/text_to_code_dataset_mmd_cleaned.parquet"
)
FENCE = re.compile(
    r"^[ \t]*```mermaid[ \t]*\r?\n(.*?)^[ \t]*```[ \t]*\r?$",
    re.MULTILINE | re.DOTALL | re.IGNORECASE,
)
QUOTED = r'"(?:\\.|[^"\\])*"'
IDENTIFIER = r"[\w.-]+"
NODE = re.compile(
    r"\|(?P<edge>[^|]+)\|"
    r"|(?<=\w)(?P<shape>\(\(\(|\(\(|\(\[|\[\[|\[\(|\{\{|\[|\(|\{)"
)
SHAPE_END = {
    "(((": ")))", "((": "))", "([": "])", "[[": "]]", "[(": ")]",
    "{{": "}}", "[": "]", "(": ")", "{": "}",
}
SUPPORTED_TYPES = {
    "timeline", "gantt", "kanban", "block-beta", "C4Context", "packet",
    "flowchart", "graph", "mindmap", "journey", "sequenceDiagram",
    "classDiagram", "erDiagram", "gitGraph",
}


@dataclass(frozen=True)
class Label:
    start: int
    end: int
    before: str = ""
    after: str = ""
    forbidden: str = ""
    group: str | None = None


def code_blocks(value):
    blocks = [match[1] for match in FENCE.finditer(value)]
    if blocks:
        return blocks
    header = value.lstrip().splitlines()
    if header and header[0].split()[0].rstrip(":") in SUPPORTED_TYPES | {"---"}:
        return [value]
    return []


def labels_in_line(line, kind):
    """Return local character spans for display text in the dataset's syntax."""
    labels = []

    def add(start, end, *, before="", after="", forbidden="", group=None):
        raw = line[start:end]
        start += len(raw) - len(raw.lstrip())
        end -= len(raw) - len(raw.rstrip())
        if start >= end:
            return
        if line[start] == line[end - 1] == '"' and re.fullmatch(QUOTED, line[start:end]):
            start += 1
            end -= 1
            forbidden += '"'
        if start < end and any(char.isalpha() for char in line[start:end]):
            labels.append(Label(start, end, before, after, forbidden, group))

    def capture(pattern, *, forbidden=""):
        match = re.match(pattern, line)
        if match:
            add(*match.span(1), forbidden=forbidden)
        return match

    if not line or line.startswith("%%"):
        return labels
    if kind == "frontmatter":
        capture(r"title:\s*(.+)", forbidden="#")
    elif re.match(r"(?:title|accTitle|accDescr)(?:\s|:)", line):
        capture(r"(?:title|accTitle|accDescr)\s*:?\s*(.+)")
    elif kind in {"timeline", "journey", "gantt", "kanban"} and line.startswith("section "):
        add(len("section "), len(line))
    elif kind == "timeline":
        start = 0
        for delimiter in re.finditer(r":(?=\s|$)", line):
            add(start, delimiter.start(), forbidden=":")
            start = delimiter.end()
        add(start, len(line), forbidden=":")
    elif kind == "journey":
        task = capture(r"(.+?)\s*:\s*\d+\s*(?::|$)", forbidden=":")
        if task:
            for actor in re.finditer(r"[^,]+", line[task.end():]):
                start, end = (task.end() + index for index in actor.span())
                add(start, end, forbidden=",:", group=line[start:end].strip())
    elif kind == "gantt":
        if not re.match(r"(?:dateFormat|axisFormat|tickInterval|todayMarker|excludes|includes|weekend|weekday|vert)\b", line):
            capture(r"(.+):[^:]+$")
    elif kind == "kanban":
        capture(r"(.+?):\s*.*\bID-", forbidden=":")
    elif kind == "sequenceDiagram":
        participant = re.fullmatch(r"(?:participant|actor)\s+(.+?)(?:\s+as\s+(.+))?", line)
        if participant:
            if participant[2] is None:
                add(*participant.span(1), before=participant[1] + " as ", forbidden=";")
            else:
                add(*participant.span(2), forbidden=";")
        elif not capture(r"(?:Note\s+[^:]+|[^:]+(?:->|--x|--\))[^:]*):\s*(.+)", forbidden=";"):
            capture(r"(?:loop|alt|else|opt|par|and|critical|option|break)\s+(.+)", forbidden=";")
    elif kind in {"flowchart", "graph", "block-beta"}:
        if line.startswith("subgraph "):
            if not capture(r"subgraph\s+[^\s\[]+\s*\[(.+)\]$", forbidden="]"):
                add(len("subgraph "), len(line), forbidden=";")
        elif not re.match(r"(?:style|classDef|class|linkStyle|click|direction)\b", line):
            pos = 0
            while match := NODE.search(line, pos):
                pos = match.end()
                if match["edge"] is not None:
                    add(*match.span("edge"), forbidden="|")
                    continue
                closing = SHAPE_END[match["shape"]]
                quoted = re.match(QUOTED, line[pos:])
                end = line.find(closing, pos + (quoted.end() if quoted else 0))
                if end != -1:
                    if quoted:
                        add(pos, end)
                    else:
                        add(pos, end, before='"', after='"', forbidden='"')
                    pos = end + len(closing)
    elif kind == "C4Context":
        call = re.match(r"(\w+)\(", line)
        if call and not call[1].startswith("Update"):
            # Keep aliases and named layout options. Translate display arguments.
            first_label = 2 if call[1].startswith("Rel") else 1
            arguments = list(re.finditer(rf'(?:{QUOTED}|[^",])+', line[call.end():]))
            for argument in arguments[first_label:]:
                value = re.match(rf"\s*({QUOTED})", argument[0])
                if value:
                    add(*(call.end() + argument.start() + index for index in value.span(1)))
    elif kind == "classDiagram":
        declaration = re.match(rf"class\s+({IDENTIFIER})(?:\s*\[({QUOTED})\])?", line)
        if declaration:
            if declaration[2]:
                add(*declaration.span(2))
            else:
                add(*declaration.span(1), before=declaration[1] + '["', after='"]', forbidden='"')
        elif not capture(rf"note(?:\s+for\s+\S+)?\s+({QUOTED})"):
            capture(r"[^:]+(?:--|\.\.)[^:]+:\s*(.+)")
    elif kind == "erDiagram":
        entity = re.fullmatch(rf'({IDENTIFIER})(?:\[({QUOTED}|[^\]]+)\])?\s*\{{', line)
        if entity:
            if entity[2]:
                add(*entity.span(2), forbidden="]")
            else:
                add(*entity.span(1), before=entity[1] + '["', after='"]', forbidden='"')
        elif not capture(r"[^:]+(?:--|\.\.)[^:]+:\s*(.+)"):
            capture(rf'\S+\s+\S+\s+(?:(?:PK|FK|UK)[,\s]+)*({QUOTED})$')
    elif kind == "gitGraph":
        for match in re.finditer(rf'\btag:\s*({QUOTED})', line):
            add(*match.span(1))
    elif kind == "packet":
        capture(rf"\d+(?:-\d+)?\s*:\s*({QUOTED})")
    elif kind == "mindmap" and not line.startswith(("::icon(", ":::", "style ")):
        add(0, len(line))
    return labels


def collect_labels(code):
    kind = None
    in_frontmatter = False
    offset = 0
    entries = {}
    for raw in code.splitlines(keepends=True):
        line = raw.strip()
        start = offset + len(raw) - len(raw.lstrip())
        offset += len(raw)
        if kind is None and line == "---":
            in_frontmatter = not in_frontmatter
        elif in_frontmatter or kind is not None:
            for label in labels_in_line(line, "frontmatter" if in_frontmatter else kind):
                span = Label(start + label.start, start + label.end, label.before, label.after,
                             label.forbidden, label.group)
                key = ("group", label.group) if label.group is not None else ("position", span.start)
                entries.setdefault(key, []).append(span)
        elif line and not line.startswith("%%"):
            kind = line.split()[0].rstrip(":")
    if kind not in SUPPORTED_TYPES:
        raise ValueError(f"Unsupported Mermaid diagram type: {kind!r}")
    return kind, list(entries.values())


def source_text(code, spans):
    label = spans[0]
    return code[label.start:label.end]


def extract(source, output):
    from pyarrow.parquet import read_table

    diagrams = []
    messages = read_table(source, columns=["messages"])["messages"]
    for row_index, row in enumerate(messages.to_pylist()):
        for message_index, message in enumerate(row or []):
            if message["from"] != "assistant" or not message["value"]:
                continue
            for block_index, code in enumerate(code_blocks(message["value"])):
                kind, entries = collect_labels(code)
                diagrams.append({
                    "file": f"{row_index:04d}-{message_index}-{block_index}.mmd",
                    "type": kind,
                    "texts": [
                        {"source": source_text(code, spans), "translation": ""}
                        for spans in entries
                    ],
                    "mermaid": code,
                })
    if not diagrams:
        raise ValueError(f"No Mermaid diagrams found in {source}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps({"version": 1, "diagrams": diagrams}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return len(diagrams), sum(len(diagram["texts"]) for diagram in diagrams)


def restore_code(diagram):
    code = diagram["mermaid"]
    kind, entries = collect_labels(code)
    if kind != diagram["type"] or len(entries) != len(diagram["texts"]):
        raise ValueError("Mermaid and texts no longer match")

    replacements = []
    for spans, item in zip(entries, diagram["texts"]):
        if item["source"] != source_text(code, spans):
            raise ValueError("Source text no longer matches the Mermaid code")
        translation = item["translation"]
        if not isinstance(translation, str):
            raise ValueError("Every translation must be a string")
        translation = translation.strip()
        if not translation or translation == item["source"]:
            continue
        for span in spans:
            if any(char in translation for char in "\r\n" + span.forbidden):
                raise ValueError(f"Translation contains a Mermaid delimiter: {item['source']!r}")
            replacements.append((span.start, span.end, span.before + translation + span.after))

    parts = []
    pos = 0
    for start, end, translation in sorted(replacements):
        parts.extend((code[pos:start], translation))
        pos = end
    parts.append(code[pos:])
    return "".join(parts)


def restore(source, output):
    data = json.loads(source.read_text(encoding="utf-8"))
    if data["version"] != 1:
        raise ValueError("Unsupported JSON version")

    files = {}
    for diagram in data["diagrams"]:
        name = diagram["file"]
        if not re.fullmatch(r"\d+-\d+-\d+\.mmd", name) or name in files:
            raise ValueError(f"Invalid or duplicate Mermaid filename: {name!r}")
        try:
            files[name] = restore_code(diagram)
        except ValueError as error:
            raise ValueError(f"{name}: {error}") from error

    output.mkdir(parents=True, exist_ok=True)
    for name, code in files.items():
        (output / name).write_text(code, encoding="utf-8", newline="")
    return len(files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    extract_parser = commands.add_parser("extract", help="Export Parquet Mermaid labels to JSON")
    extract_parser.add_argument("output", type=Path, help="Output JSON file")
    extract_parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE, help="Input Parquet")
    restore_parser = commands.add_parser("restore", help="Restore .mmd files from translation JSON")
    restore_parser.add_argument("source", type=Path, help="Input translation JSON")
    restore_parser.add_argument("output", type=Path, help="Output directory for .mmd files")
    args = parser.parse_args()

    try:
        if args.command == "extract":
            diagrams, labels = extract(args.source, args.output)
            print(f"Exported {diagrams} diagrams and {labels} translation entries to {args.output}")
        else:
            diagrams = restore(args.source, args.output)
            print(f"Restored {diagrams} Mermaid files to {args.output}")
    except (OSError, TypeError, ValueError, KeyError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
