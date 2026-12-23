"""Render each dataset Mermaid diagram to SVG with the Mermaid CLI."""

import argparse
import json
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from xml.etree import ElementTree


DEFAULT_DATASET = Path(__file__).with_name("test_zh-tw.json")
SVG_ROOT = "{http://www.w3.org/2000/svg}svg"


def render(code: str, command: list[str], timeout: float, directory: Path) -> str | None:
    source = directory / "diagram.mmd"
    output = directory / "diagram.svg"
    source.write_text(code, encoding="utf-8")
    try:
        result = subprocess.run(
            [*command, "-i", str(source), "-o", str(output)],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return f"渲染超過 {timeout:g} 秒"

    if result.returncode:
        diagnostic = result.stderr.strip() or result.stdout.strip()
        return diagnostic.split("\n    at ", 1)[0] or f"mmdc 結束碼為 {result.returncode}"
    try:
        root = ElementTree.parse(output).getroot()
    except (FileNotFoundError, ElementTree.ParseError) as exc:
        return f"無法讀取生成的 SVG：{exc}"
    if root.tag != SVG_ROOT or not len(root):
        return "mmdc 未產生有效的 SVG 圖表"
    return None


def check_row(item: tuple[int, object], command: list[str], timeout: float) -> str | None:
    index, row = item
    code = row.get("mermaid") if isinstance(row, dict) else None
    if not isinstance(code, str) or not code.strip():
        error = "mermaid 欄位缺少有效的非空字串"
    else:
        with tempfile.TemporaryDirectory(prefix="mermaid-check-") as temp:
            error = render(code, command, timeout, Path(temp))
    if error is None:
        return None

    location = f"JSON[{index}]（第 {index + 1} 筆）"
    parquet = row.get("parquet") if isinstance(row, dict) else None
    if isinstance(parquet, dict) and "row_index" in parquet:
        location += f" / Parquet row_index={parquet['row_index']}"
        if "mermaid_block_index" in parquet:
            location += f", mermaid_block_index={parquet['mermaid_block_index']}"
    return f"{location}\n{error}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", nargs="?", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--mmdc", default="mmdc", help="Mermaid CLI executable or path")
    parser.add_argument("--puppeteer-config", type=Path, help="Puppeteer config JSON for mmdc")
    parser.add_argument("--timeout", type=int, default=60, help="Seconds per diagram (default: 60)")
    parser.add_argument("--jobs", type=int, default=1, help="Parallel renders (default: 1)")
    args = parser.parse_args()
    if args.timeout < 1 or args.jobs < 1:
        parser.error("--timeout 和 --jobs 必須大於 0")

    try:
        with args.dataset.open(encoding="utf-8") as source:
            rows = json.load(source)
    except (OSError, ValueError) as exc:
        print(f"無法讀取資料集：{exc}", file=sys.stderr)
        return 2
    if not isinstance(rows, list) or not rows:
        print("資料集必須是非空的 JSON 陣列", file=sys.stderr)
        return 2

    command = [args.mmdc]
    if args.puppeteer_config is not None:
        command.extend(["-p", str(args.puppeteer_config)])
    try:
        with tempfile.TemporaryDirectory(prefix="mermaid-check-") as temp:
            error = render("flowchart TD\n    A --> B\n", command, args.timeout, Path(temp))
        if error:
            print(f"Mermaid 渲染器啟動測試失敗：\n{error}", file=sys.stderr)
            return 2

        failures = 0
        check = partial(check_row, command=command, timeout=args.timeout)
        with ThreadPoolExecutor(max_workers=args.jobs) as executor:
            for error in executor.map(check, enumerate(rows)):
                if error:
                    failures += 1
                    print(f"\n{error}", flush=True)
    except FileNotFoundError as exc:
        print(f"找不到執行檔或必要檔案：{exc}", file=sys.stderr)
        print("可用 npm install -g @mermaid-js/mermaid-cli 安裝 mmdc。", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"無法完成 Mermaid 檢查：{exc}", file=sys.stderr)
        return 2

    print(f"\n共 {len(rows)} 筆，成功 {len(rows) - failures} 筆，失敗 {failures} 筆。")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
