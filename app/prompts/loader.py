from pathlib import Path

PROMPT_DIR = Path(__file__).resolve().parent


def load_prompt(filename: str) -> str:
    return (PROMPT_DIR / filename).read_bytes().decode("utf-8")