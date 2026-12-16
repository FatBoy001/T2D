"""Download Mermaid text-to-code data and export it as offline HTML."""

import argparse
from pathlib import Path

from huggingface_hub import hf_hub_download

from app.viewdataset.export_dataset_html import export_dataset


DEFAULT_DATA_DIR = Path(__file__).with_name("data")
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[2] / "viewdataset" / "omnidiagram_html"

# The SFT restored file already contains the rows from all seven restored parts.
DATASETS = (
    ("SFT", "train_sft", "text_to_code_dataset_mmd_cleaned_restored.parquet"),
    ("RL", "train_rl", "train_text2code_mermaid_ready_nothink.parquet"),
    ("Test", "test", "text_to_code_dataset_mmd_cleaned.parquet"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--local-only", action="store_true", help="Export already downloaded files")
    args = parser.parse_args()

    sources = []
    for label, split, filename in DATASETS:
        folder = args.data_dir / split
        source = folder / filename
        if args.local_only:
            if not source.is_file():
                parser.error(f"Missing {source}. Run again without --local-only to download it.")
        else:
            print(f"{label}: {filename}", flush=True)
            source = Path(hf_hub_download(
                repo_id=f"Y36521478Y/omnidiagram_{split}",
                filename=filename,
                repo_type="dataset",
                local_dir=folder,
            ))
        sources.append((label, source))

    index = export_dataset(sources, args.output, title="OmniDiagram · Mermaid Text-to-Code")
    print(f"Open {index.resolve()}")


if __name__ == "__main__":
    main()
