import logging
import re
import subprocess
import tempfile
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

from crystalbleu import SmoothingFunction, sentence_bleu
from nltk.util import ngrams

logger = logging.getLogger(__name__)


def _unwrap_code(code: str) -> str:
    code = code.strip()
    fenced_code = re.fullmatch(
        r"```[^\r\n]*\r?\n(.*?)^```", code, re.DOTALL | re.MULTILINE
    )
    if fenced_code:
        return fenced_code.group(1)
    return code


def _tokenize_code(code: str) -> list[str]:
    return re.findall(r"\w+|[^\w\s]", _unwrap_code(code))


class Evaluate:
    # Mermaid CLI
    @staticmethod
    def mmd_evaluate(code: str) -> bool:
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "output.svg"

            result = subprocess.run(
                ["mmdc.cmd", "-i", "-", "-o", str(output_path), "-q"],
                input=_unwrap_code(code),
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=60,
            )

            return result.returncode == 0 and output_path.is_file()

    @staticmethod
    def bleu_evaluate(
        code: str,
        reference: str,
        corpus: Iterable[str] | None = None,
        *,
        top_k: int = 500,
    ) -> float:
        """Score generated code against a reference on a scale from 0 to 1.

        Omit corpus to compute BLEU. For CrystalBLEU, provide separate code
        samples in the same language to identify common 1–4-grams to ignore.
        """
        if top_k < 1:
            raise ValueError("top_k must be positive")

        reference_tokens = _tokenize_code(reference)
        if not reference_tokens:
            raise ValueError("reference must contain code")

        code_tokens = _tokenize_code(code)
        if not code_tokens:
            return 0.0

        ignoring = None
        if corpus is not None:
            if isinstance(corpus, str):
                corpus = (corpus,)
            frequencies = Counter()
            for sample in corpus:
                tokens = _tokenize_code(sample)
                for order in range(1, 5):
                    frequencies.update(ngrams(tokens, order))
            if not frequencies:
                raise ValueError("corpus must contain code")
            ignoring = dict(frequencies.most_common(top_k))

        return float(
            sentence_bleu(
                [reference_tokens],
                code_tokens,
                smoothing_function=SmoothingFunction().method1,
                auto_reweigh=True,
                ignoring=ignoring,
            )
        )
