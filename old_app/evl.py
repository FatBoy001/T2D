"""Score FlowBench Mermaid PNGs with a local OpenAI-compatible vision endpoint.

Run: python3 app/evl.py
Rows retain input order and are matched to tasks/reference PNGs by index.
是否有圖片 is 1/0 for generated PNG presence. Missing images receive zero
scores; failed evaluations have blank scores. API/format failures are
written to evl.errors.json and cause a nonzero exit status. Results are saved
after each completed row. Re-running replaces the output.
"""

s_task_prompt_template = """You are an excellent judge at evaluating a visualization plot according to the given task. You will be giving scores on how well the plot image matches the task. The generated plot will be given to you as an image. Please score how well the plot matches the task. Score it on a scale from 0 to 100. Scoring should be carried out in the following aspect: Task adherence: how the plot corresponds to the task given below (begins from [PLOT TASK] token) After scoring from the above aspect, please give a final score. Do not write anything else. The final score is preceded by the [FINAL SCORE] token. For example [FINAL SCORE]: 40

[PLOT TASK]"""

s_vis_prompt_template = """You are an excellent judge at evaluating visualization plots between a model generated plot and the ground truth. You will be giving scores on how well it matches the ground truth plot.

The generated plot will be given to you as the first figure.

Another plot will be given to you as the second figure, which is the desired outcome of the user query, meaning it is the ground truth for you to reference. Please compare the two figures head-to-head and rate them.

Suppose the second figure has a score of 100, rate the first figure on a scale from 0 to 100.

Scoring should be carried out in the following aspect:

Plot correctness:
Compare closely between the generated plot and the ground truth...

After scoring from the above aspect, please give a final score. Do not write anything else. The final score is preceded by the [FINAL SCORE] token.

For example [FINAL SCORE]: 40"""
import argparse
import base64
import csv
import json
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ['資料index', '是否有圖片', 'S_task', 'S_vis']


def read_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        if path.suffix.lower() == '.jsonl':
            rows = []
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f'{path}: invalid JSON at line {line_number}: {exc.msg}') from exc
                if not isinstance(record, dict) or any(
                    not isinstance(record.get(key), str) or not record[key].strip()
                    for key in ('id', 'text')
                ):
                    raise ValueError(f'{path}: line {line_number} requires non-empty id/text strings')
                rows.append({'index': record['id'], 'user': record['text']})
        else:
            rows = list(csv.DictReader(handle))
    if any('index' not in row for row in rows):
        raise ValueError(f'{path}: missing index column')
    indices = [row['index'] for row in rows]
    if len(indices) != len(set(indices)):
        raise ValueError(f'{path}: duplicate indices')
    return rows


def request_json(url, payload=None, timeout=180):
    data = None if payload is None else json.dumps(payload).encode('utf-8')
    request = urllib.request.Request(
        url, data=data, headers={'Content-Type': 'application/json'}
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f'HTTP {exc.code}: {exc.read().decode()[:2000]}') from exc


def image_content(path):
    encoded = base64.b64encode(path.read_bytes()).decode('ascii')
    return {'type': 'image_url', 'image_url': {'url': f'data:image/png;base64,{encoded}'}}


def parse_score(content):
    matches = re.findall(r'\[FINAL SCORE\]\s*:\s*(\d+(?:\.\d+)?)\s*$', content or '')
    if len(matches) != 1 or not 0 <= float(matches[0]) <= 100:
        raise ValueError(f'Invalid score response: {str(content)[:300]}')
    return float(matches[0])


def score(args, model, prompt, images):
    payload = {
        'model': model,
        'messages': [{'role': 'system', 'content': 'Return exactly one line: [FINAL SCORE]: <number from 0 to 100>. Do not include explanations or Markdown formatting.'}, {'role': 'user', 'content': [
            {'type': 'text', 'text': prompt}, *images,
        ]}],
        'temperature': 0,
        'max_tokens': args.max_tokens,
        'chat_template_kwargs': {'thinking': False, 'enable_thinking': False},
    }
    for attempt in range(args.retries + 1):
        try:
            response = request_json(args.base_url.rstrip('/') + '/chat/completions', payload, args.timeout)
            choice = response['choices'][0]
            if choice.get('finish_reason') == 'length':
                raise ValueError('Model response exceeded max_tokens')
            return parse_score(choice['message']['content'])
        except Exception:
            if attempt == args.retries:
                raise
            time.sleep(2 ** attempt)


def evaluate(args, model, row, truth):
    index = row['index']
    generated = args.images / f'{index}.png'
    result = dict(zip(FIELDS, [index, int(generated.is_file()), '', '']))
    errors = []
    if not generated.is_file():
        result.update(S_task=0, S_vis=0)
        return result, errors
    if index not in truth:
        return result, [{'index': index, 'error': 'Missing ground-truth row'}]
    try:
        first = image_content(generated)
    except OSError as exc:
        return result, [{'index': index, 'error': str(exc)}]
    for metric in ['S_task', 'S_vis']:
        try:
            if metric == 'S_task':
                prompt = s_task_prompt_template + '\n' + truth[index]['user']
                images = [first]
            else:
                prompt = s_vis_prompt_template
                images = [first, image_content(args.ground_truth_images / f'{index}.png')]
            result[metric] = score(args, model, prompt, images)
        except Exception as exc:
            errors.append({'index': index, 'metric': metric, 'error': str(exc)})
    return result, errors


def save(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description='Evaluate generated Mermaid PNGs against tasks and reference PNGs.')
    parser.add_argument('--input', type=Path, default=ROOT / 'app/result/flowbench/output.csv')
    parser.add_argument('--images', type=Path, default=ROOT / 'app/result/flowbench/mermaid_png')
    parser.add_argument('--ground-truth', type=Path, default=ROOT / 'dataset/rawdata/FlowBenchCleanData/Data.jsonl',
                        help='Reference tasks: FlowBench JSONL (id/text) or CSV (index/user)')
    parser.add_argument('--ground-truth-images', type=Path, default=ROOT / 'dataset/rawdata/FlowBenchCleanData/mermaid_png')
    parser.add_argument('--output', type=Path, default=ROOT / 'app/result/flowbench/evl.csv')
    parser.add_argument('--base-url', default='http://127.0.0.1:8000/v1')
    parser.add_argument('--model', default=None)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--timeout', type=float, default=180)
    parser.add_argument('--max-tokens', type=int, default=2048)
    parser.add_argument('--retries', type=int, default=2)
    parser.add_argument('--limit', type=int, default=None, help='Evaluate only the first N CSV rows')
    args = parser.parse_args()
    if args.workers < 1 or args.retries < 0 or (args.limit is not None and args.limit < 1):
        parser.error('workers/limit must be positive; retries must be nonnegative')
    rows = read_rows(args.input)
    if args.limit is not None:
        rows = rows[:args.limit]
    truth = {row['index']: row for row in read_rows(args.ground_truth)}
    results = [dict(zip(FIELDS, [row['index'], int((args.images / (row['index'] + '.png')).is_file()), '', ''])) for row in rows]
    for result in results:
        if not result['是否有圖片']:
            result.update(S_task=0, S_vis=0)
    save(args.output, results)
    model = args.model
    if model is None:
        models = request_json(args.base_url.rstrip('/') + '/models', timeout=args.timeout)['data']
        if len(models) != 1:
            raise ValueError('Specify --model when the endpoint does not serve exactly one model')
        model = models[0]['id']
    print(f'Model: {model}; rows: {len(rows)}', flush=True)
    errors = []
    error_path = args.output.with_suffix('.errors.json')
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(evaluate, args, model, row, truth): i for i, row in enumerate(rows)}
        for completed, future in enumerate(as_completed(futures), 1):
            position = futures[future]
            results[position], failures = future.result()
            errors.extend(failures)
            save(args.output, results)
            error_path.write_text(json.dumps(errors, ensure_ascii=False, indent=2), encoding='utf-8')
            print(f'[{completed}/{len(rows)}] index={rows[position]["index"]} {results[position]} errors={len(failures)}', flush=True)
    print(f'Saved {args.output}; evaluation errors: {len(errors)}', flush=True)
    return 1 if errors else 0


if __name__ == '__main__':
    raise SystemExit(main())
