"""Summarize evl.csv, including zero scores for missing renderings."""

import argparse
import csv
import math
from pathlib import Path
from statistics import mean, median


def summarize(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        required = {'是否有圖片', 'S_task', 'S_vis'}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError('CSV 必須包含 是否有圖片、S_task、S_vis 欄位')
        rows = list(reader)
    if not rows:
        raise ValueError('CSV 沒有資料，無法計算統計值')

    scores = {'S_task': [], 'S_vis': []}
    successes = 0
    for line, row in enumerate(rows, 2):
        if row['是否有圖片'] not in ('0', '1'):
            raise ValueError(f'第 {line} 列：是否有圖片 必須為 0 或 1')
        successes += int(row['是否有圖片'])
        for metric in scores:
            try:
                value = float(row[metric])
            except (ValueError, TypeError) as exc:
                raise ValueError(f'第 {line} 列：{metric} 缺少有效分數，請先完成評分') from exc
            if not math.isfinite(value) or not 0 <= value <= 100:
                raise ValueError(f'第 {line} 列：{metric} 必須介於 0 至 100')
            if row['是否有圖片'] == '0' and value != 0:
                raise ValueError(f'第 {line} 列：缺圖的 {metric} 應為 0')
            scores[metric].append(value)

    return {
        'total': len(rows),
        'successes': successes,
        'success_rate': successes / len(rows),
        'scores': {
            metric: {'mean': mean(values), 'median': median(values)}
            for metric, values in scores.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description='統計評分平均值、中位數與圖片渲染成功率（包含缺圖的 0 分）')
    parser.add_argument('--input', type=Path, default=Path(__file__).resolve().parent / 'result/flowbench/evl.csv')
    args = parser.parse_args()
    try:
        report = summarize(args.input)
    except (OSError, ValueError) as exc:
        parser.exit(1, f'錯誤：{exc}\n')
    print(f'總筆數：{report["total"]}')
    print(f'成功率：{report["success_rate"]:.2%}（{report["successes"]}/{report["total"]}）')
    print('分數統計包含無法渲染的 0 分：')
    for metric, stats in report['scores'].items():
        print(f'{metric}：平均值 {stats["mean"]:.2f}，中位數 {stats["median"]:.2f}')


if __name__ == '__main__':
    main()
