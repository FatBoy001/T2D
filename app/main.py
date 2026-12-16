import argparse
import csv
import logging
from itertools import islice
from pathlib import Path
from subprocess import TimeoutExpired
from time import perf_counter

from pyarrow.parquet import ParquetFile
from transformers.generation.streamers import BaseStreamer

from app.debug.logger import setup_logger
from app.omnidiagram.config import OmniDiagramConfig
from app.omnidiagram.evaluate import Evaluate
from app.omnidiagram.model import OmniDiagram

logger = logging.getLogger(__name__)



APP_DIR = Path(__file__).resolve().parent
DATASET_PATH = (
    APP_DIR / "dataset" / "omnidataset" / "data" / "test_zh-tw"
    / "text_to_code_dataset_mmd_cleaned.parquet"
)
DEFAULT_OUTPUT_PATH = APP_DIR.parent / "results.csv"
CSV_FIELDS = ["row_number", "model_output", "blue", "render_success"]


class GenerationProgress(BaseStreamer):
    def __init__(self, row_number: int, total_rows: int, max_new_tokens: int) -> None:
        self.row_number = row_number
        self.total_rows = total_rows
        self.max_new_tokens = max_new_tokens
        # The first streamer update contains the prompt.
        self.generated_tokens = -1

    def put(self, value) -> None:
        self.generated_tokens += 1
        if self.generated_tokens and self.generated_tokens % 128 == 0:
            logger.info(
                "Row %d/%d | generated %d/%d tokens",
                self.row_number, self.total_rows, self.generated_tokens, self.max_new_tokens,
            )

    def end(self) -> None:
        if self.generated_tokens >= self.max_new_tokens:
            logger.warning("Row %d/%d | reached the generation token limit",
                           self.row_number, self.total_rows)


def completed_row_count(output_path: Path) -> int:
    with output_path.open(encoding="utf-8-sig", newline="") as output:
        reader = csv.reader(output, strict=True)
        if next(reader, None) != CSV_FIELDS:
            raise ValueError(f"Unexpected CSV header in {output_path}")
        count = 0
        for count, row in enumerate(reader, start=1):
            if len(row) != len(CSV_FIELDS) or row[0] != str(count):
                raise ValueError(f"Invalid result for row {count} in {output_path}")
        return count


def evaluate_dataset(dataset_path: Path, output_path: Path, *, resume: bool = False) -> None:
    with ParquetFile(dataset_path) as dataset:
        total_rows = dataset.metadata.num_rows
        resuming = resume and output_path.exists()
        completed = completed_row_count(output_path) if resuming else 0
        if completed > total_rows:
            raise ValueError(f"{output_path} contains more rows than {dataset_path}")
        if not resuming:
            with output_path.open("w", encoding="utf-8-sig", newline="") as output:
                csv.writer(output).writerow(CSV_FIELDS)
        if completed == total_rows:
            logger.info("All %d results are in %s", total_rows, output_path)
            return
        if completed:
            logger.info("Resuming at row %d/%d", completed + 1, total_rows)

        batches = dataset.iter_batches(columns=["messages"])
        rows = (row for batch in batches for row in batch.to_pylist())
        remaining_rows = islice(rows, completed, None)
        config = OmniDiagramConfig()
        with OmniDiagram(config) as model:
            for row_number, row in enumerate(remaining_rows, start=completed + 1):
                messages = {message["from"]: message["value"] for message in row["messages"]}
                logger.info(
                    "Row %d/%d | generating (up to %d tokens)",
                    row_number, total_rows, config.max_new_tokens,
                )
                started_at = perf_counter()
                result = model.generate(
                    messages["user"],
                    max_new_tokens=config.max_new_tokens,
                    streamer=GenerationProgress(row_number, total_rows, config.max_new_tokens),
                )
                logger.info(
                    "Row %d/%d | generation finished in %.1fs, scoring BLEU",
                    row_number, total_rows, perf_counter() - started_at,
                )
                bleu = Evaluate.bleu_evaluate(result, messages["assistant"])
                logger.info("Row %d/%d | rendering Mermaid", row_number, total_rows)
                try:
                    render_success = Evaluate.mmd_evaluate(result)
                except TimeoutExpired:
                    logger.warning("Mermaid render timed out for row %d", row_number)
                    render_success = False

                with output_path.open("a", encoding="utf-8", newline="") as output:
                    csv.writer(output).writerow((row_number, result, bleu, str(render_success).lower()))
                logger.info(
                    "Row %d/%d | BLEU: %.4f | render: %s",
                    row_number, total_rows, bleu, render_success,
                )

    logger.info("Saved %d results to %s", total_rows, output_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate OmniDiagram on the zh-TW test dataset.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH, help="Output CSV path")
    parser.add_argument("--resume", action="store_true", help="Append after the last saved row")
    args = parser.parse_args()
    setup_logger()
    evaluate_dataset(DATASET_PATH, args.output, resume=args.resume)


if __name__ == "__main__":
    main()
