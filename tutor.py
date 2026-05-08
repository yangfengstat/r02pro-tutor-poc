"""R02Pro Tutor: retrieve from FAISS index, generate via Portkey gpt-4o.

Public API:

    from tutor import Tutor
    t = Tutor()
    result = t.ask("How do I create a sequence of even numbers from 2 to 20?",
                   mode="socratic")
    # result["answer"], result["sources"]
"""

from __future__ import annotations

import random
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal, TypeVar

import faiss
import numpy as np
import pandas as pd
from portkey_ai import Portkey

from config import (
    CHAT_MODEL,
    CONTEXT_CHAR_BUDGET,
    EMBED_MODEL,
    PORTKEY_BASE_URL,
    TOP_K,
    portkey_api_key,
)

T = TypeVar("T")
RATE_LIMIT_HINT = re.compile(r"retry after (\d+)\s*seconds?", re.IGNORECASE)
RATE_LIMIT_FLOOR = 20.0
MAX_ATTEMPTS = 6


def _is_rate_limit(exc: Exception) -> bool:
    msg = str(exc)
    return "429" in msg or "rate limit" in msg.lower() or "RateLimitReached" in msg


def _retry(call: Callable[[], T], label: str) -> T:
    """Run `call`, retrying transient errors (especially 429) up to MAX_ATTEMPTS."""
    for attempt in range(MAX_ATTEMPTS):
        try:
            return call()
        except Exception as e:
            if attempt == MAX_ATTEMPTS - 1:
                raise
            if _is_rate_limit(e):
                m = RATE_LIMIT_HINT.search(str(e))
                hint = int(m.group(1)) if m else 0
                wait = max(RATE_LIMIT_FLOOR, hint + 5) + random.random() * 3
                print(f"  [{label}] 429; sleeping {wait:.1f}s")
            else:
                wait = min(30, 2**attempt) + random.random()
                print(f"  [{label}] {type(e).__name__}; sleeping {wait:.1f}s")
            time.sleep(wait)
    raise RuntimeError(f"{label}: exhausted {MAX_ATTEMPTS} attempts")

PROMPT_DIR = Path(__file__).parent / "prompts"
INDEX_DIR = Path(__file__).parent / "index"

Mode = Literal["direct", "socratic", "explain_error"]


SECTION_FILENAME_RE = re.compile(r"^(\d+\.\d+)_(.+)\.Rmd$")


def _format_tag(source_file: str) -> str:
    """Render a clean citation tag from a source filename.

    e.g. '02.05_Vector_Subsetting_and_Modifying_Values.Rmd'
       -> '[02.05 Vector Subsetting and Modifying Values]'
    """
    m = SECTION_FILENAME_RE.match(source_file)
    if m:
        return f"[{m.group(1)} {m.group(2).replace('_', ' ')}]"
    stem = source_file[:-4] if source_file.endswith(".Rmd") else source_file
    return f"[{stem.replace('_', ' ')}]"


@dataclass
class Source:
    source_file: str
    chapter: str
    section_title: str
    score: float

    def short_tag(self) -> str:
        return _format_tag(self.source_file)


def _build_context(rows: pd.DataFrame, scores: np.ndarray) -> tuple[str, list[Source]]:
    """Concatenate retrieved chunks into a context block, capped by char budget."""
    parts: list[str] = []
    sources: list[Source] = []
    used = 0
    for (_, row), score in zip(rows.iterrows(), scores):
        tag = _format_tag(str(row["source_file"]))
        block = f"--- EXCERPT {tag} (source: {row['source_file']}) ---\n{row['text']}\n"
        if used + len(block) > CONTEXT_CHAR_BUDGET and parts:
            break
        parts.append(block)
        used += len(block)
        sources.append(
            Source(
                source_file=row["source_file"],
                chapter=str(row["chapter"]),
                section_title=str(row["section_title"]),
                score=float(score),
            )
        )
    return "\n".join(parts), sources


class Tutor:
    """Retrieval-augmented R tutor grounded in R02Pro."""

    def __init__(self, index_dir: Path | str = INDEX_DIR) -> None:
        index_dir = Path(index_dir)
        faiss_path = index_dir / "r02pro.faiss"
        parquet_path = index_dir / "r02pro.parquet"
        if not faiss_path.exists() or not parquet_path.exists():
            raise FileNotFoundError(
                f"Index files not found in {index_dir}; run build_index.py first"
            )
        self.index = faiss.read_index(str(faiss_path))
        self.metadata = pd.read_parquet(parquet_path)
        self.client = Portkey(base_url=PORTKEY_BASE_URL, api_key=portkey_api_key())
        self.prompts = {
            "direct": (PROMPT_DIR / "direct.txt").read_text(encoding="utf-8"),
            "socratic": (PROMPT_DIR / "socratic.txt").read_text(encoding="utf-8"),
            "explain_error": (PROMPT_DIR / "explain_error.txt").read_text(encoding="utf-8"),
        }

    def _embed_query(self, query: str) -> np.ndarray:
        response = _retry(
            lambda: self.client.embeddings.create(
                input=[query],
                model=EMBED_MODEL,
                encoding_format="float",
            ),
            label="embed",
        )
        raw = response.data[0].embedding
        if isinstance(raw, str):
            import base64

            decoded = base64.b64decode(raw)
            vec = np.frombuffer(decoded, dtype=np.float32).copy()
        else:
            vec = np.asarray(raw, dtype=np.float32)
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec.reshape(1, -1)

    def retrieve(self, query: str, k: int = TOP_K) -> tuple[pd.DataFrame, np.ndarray]:
        qvec = self._embed_query(query)
        scores, ids = self.index.search(qvec, k)
        rows = self.metadata.iloc[ids[0]].reset_index(drop=True)
        return rows, scores[0]

    def ask(
        self,
        query: str,
        mode: Mode = "direct",
        *,
        code: str | None = None,
        error: str | None = None,
        k: int = TOP_K,
    ) -> dict:
        """Answer a question. For mode='explain_error', pass code and error."""
        if mode not in self.prompts:
            raise ValueError(f"unknown mode: {mode}")

        rows, scores = self.retrieve(query, k=k)
        context, sources = _build_context(rows, scores)

        system_prompt = self.prompts[mode]

        if mode == "explain_error":
            if not code or not error:
                raise ValueError("explain_error mode requires `code` and `error` args")
            user_message = (
                f"EXCERPTS:\n{context}\n\n"
                f"STUDENT QUESTION: {query}\n\n"
                f"CODE:\n```r\n{code}\n```\n\n"
                f"ERROR:\n{error}"
            )
        else:
            user_message = (
                f"EXCERPTS:\n{context}\n\n"
                f"STUDENT QUESTION: {query}"
            )

        response = _retry(
            lambda: self.client.chat.completions.create(
                model=CHAT_MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message},
                ],
                max_tokens=800,
                temperature=0.2,
            ),
            label="chat",
        )
        answer = response.choices[0].message.content

        return {
            "answer": answer,
            "sources": [
                {
                    "source_file": s.source_file,
                    "chapter": s.chapter,
                    "section_title": s.section_title,
                    "score": round(s.score, 3),
                    "tag": s.short_tag(),
                }
                for s in sources
            ],
            "mode": mode,
        }
