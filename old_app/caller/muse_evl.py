"""Render and evaluate Muse Glimmer's FlowBench output.

Run with python3 app/museglimmer/muse_evl.py.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import re
import sys
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ''):
    sys.path.insert(0, str(ROOT))

from app.evl import FIELDS, evaluate, read_rows, request_json, save

FLOWBENCH = ROOT / 'app/result/flowbench'
REFERENCES = ROOT / 'dataset/rawdata/FlowBenchCleanData'
MERMAID_BLOCK = re.compile(
    r'^\s*```mermaid[^\S\r\n]*\r?\n(.*?)^[ \t]*```[ \t]*\r?$',
    re.IGNORECASE | re.MULTILINE | re.DOTALL,
)
PNG_SIGNATURE = b'\x89PNG\r\n\x1a\n'


def render(args, row):
    index = row['index']
    try:
        output = (row.get('model_output') or '').strip()
        block = MERMAID_BLOCK.search(output)
        mermaid = (block[1] if block else output).strip()
        if not mermaid or (block is None and mermaid.startswith('```')):
            raise ValueError('Missing or incomplete Mermaid code')
        if not index or Path(index).name != index or index in {'.', '..'}:
            raise ValueError('Invalid image index')

        request = urllib.request.Request(
            args.render_url,
            data=json.dumps({'mermaid': mermaid}, ensure_ascii=False).encode('utf-8'),
            headers={'Content-Type': 'application/json'},
        )
        for attempt in range(args.retries + 1):
            try:
                with urllib.request.urlopen(request, timeout=args.timeout) as response:
                    png = response.read()
                break
            except urllib.error.HTTPError as exc:
                with exc:
                    details = exc.read(2000).decode('utf-8', errors='replace')
                if attempt == args.retries or exc.code not in {429, 502, 503, 504}:
                    raise RuntimeError(f'HTTP {exc.code}: {details}') from exc
                time.sleep(2 ** attempt)
        if not png.startswith(PNG_SIGNATURE):
            raise ValueError('Renderer did not return a PNG')
        destination = args.images / f'{index}.png'
        temporary = destination.with_suffix('.png.tmp')
        temporary.write_bytes(png)
        temporary.replace(destination)
    except (OSError, ValueError, RuntimeError) as exc:
        return {'index': index, 'stage': 'render', 'error': str(exc)}
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=FLOWBENCH / 'muse_api_parallel.csv')
    parser.add_argument('--images', type=Path, default=FLOWBENCH / 'muse_mermaid_png')
    parser.add_argument('--ground-truth', type=Path, default=REFERENCES / 'Data.jsonl')
    parser.add_argument('--ground-truth-images', type=Path, default=REFERENCES / 'mermaid_png')
    parser.add_argument('--output', type=Path, default=FLOWBENCH / 'muse_evl.csv')
    parser.add_argument('--render-url', default='http://127.0.0.1:7000/render')
    parser.add_argument('--base-url', default='http://127.0.0.1:8000/v1')
    parser.add_argument('--model')
    parser.add_argument('--workers', type=int, default=4, help='Number of concurrent scoring requests')
    parser.add_argument('--timeout', type=float, default=180)
    parser.add_argument('--max-tokens', type=int, default=2048)
    parser.add_argument('--retries', type=int, default=2)
    parser.add_argument('--limit', type=int, help='Process only the first N CSV rows')
    parser.add_argument('--render-only', action='store_true', help='Save PNGs without contacting the judge')
    args = parser.parse_args()
    if min(args.workers, args.timeout, args.max_tokens) <= 0 or args.retries < 0:
        parser.error('workers, timeout and max-tokens must be positive; retries must be nonnegative')
    if args.limit is not None and args.limit < 1:
        parser.error('limit must be positive')
    error_path = args.output.with_suffix('.errors.json')
    if args.images.resolve() == args.ground_truth_images.resolve():
        parser.error('Generated and reference images need different directories')
    protected = {args.input.resolve(), args.ground_truth.resolve()}
    if {args.output.resolve(), error_path.resolve()} & protected:
        parser.error('Output and error files must be separate from input files')

    try:
        rows = read_rows(args.input)[:args.limit]
        truth = {} if args.render_only else {row['index']: row for row in read_rows(args.ground_truth)}
        if any('model_output' not in row for row in rows):
            raise ValueError(f'{args.input}: missing model_output column')
        args.images.mkdir(parents=True, exist_ok=True)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    results = [dict(zip(FIELDS, [row['index'], '', '', ''])) for row in rows]
    errors = []
    save(args.output, results)
    error_path.write_text('[]\n', encoding='utf-8')
    # The renderer accepts a single request at a time.
    for position, row in enumerate(rows):
        failure = render(args, row)
        result = results[position]
        result['是否有圖片'] = int(failure is None)
        if failure is not None:
            result.update(S_task=0, S_vis=0)
            errors.append(failure)
        save(args.output, results)
        error_path.write_text(json.dumps(errors, ensure_ascii=False, indent=2), encoding='utf-8')
        status = 'PNG saved' if failure is None else failure['error']
        print(f'[Render {position + 1}/{len(rows)}] index={row["index"]}: {status}', flush=True)

    rendered = [i for i, result in enumerate(results) if result['是否有圖片']]
    if rendered and not args.render_only:
        model = args.model
        if model is None:
            try:
                models = request_json(args.base_url.rstrip('/') + '/models', timeout=args.timeout)['data']
                if len(models) != 1:
                    raise ValueError('Specify --model when the endpoint does not serve exactly one model')
                model = models[0]['id']
            except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
                errors.append({'stage': 'judge', 'error': str(exc)})
                print(f'Judge unavailable: {exc}', file=sys.stderr, flush=True)

        if model is not None:
            print(f'Judge model: {model}', flush=True)
            with ThreadPoolExecutor(max_workers=args.workers) as executor:
                pending = {executor.submit(evaluate, args, model, rows[i], truth): i for i in rendered}
                for completed, future in enumerate(as_completed(pending), 1):
                    position = pending[future]
                    results[position], failures = future.result()
                    errors.extend(failures)
                    save(args.output, results)
                    error_path.write_text(json.dumps(errors, ensure_ascii=False, indent=2), encoding='utf-8')
                    print(f'[Score {completed}/{len(rendered)}] {results[position]} errors={len(failures)}', flush=True)

    error_path.write_text(json.dumps(errors, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Saved {args.output}; PNGs: {len(rendered)}/{len(rows)}; errors: {len(errors)}', flush=True)
    return int(bool(errors))


if __name__ == '__main__':
    raise SystemExit(main())
