"""Parse R02Pro .Rmd files into clean text chunks.

Reads every .Rmd file under --source, strips bookdown/knitr noise, splits each
file by H1/H2 headings, further splits long sections by paragraph, and writes
the result to chunks.json.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from config import CHUNK_MIN_CHARS, CHUNK_OVERLAP_CHARS, CHUNK_TARGET_CHARS

YAML_BLOCK_RE = re.compile(r"\A---\n.*?\n---\n", re.DOTALL)
KNITR_CHUNK_RE = re.compile(r"```\{r[^}]*\}\n(.*?)\n```", re.DOTALL)
INCLUDE_GRAPHICS_RE = re.compile(r".*include_graphics.*\n?")
OPTS_CHUNK_RE = re.compile(r".*opts_chunk\$set.*?\)\n?", re.DOTALL)
BOOKDOWN_REF_RE = re.compile(r"\\@ref\([^)]+\)|\(\\#[^)]+\)|\{-\}|\{#[^}]+\}")
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.MULTILINE)

# File patterns to skip.
SKIP_FILENAMES = {"index.Rmd", "15.00_References.Rmd"}
SKIP_PREFIXES = ("_",)


@dataclass
class Chunk:
    chunk_id: str
    source_file: str
    chapter: str
    section_title: str
    text: str


def clean_rmd(raw: str) -> str:
    """Strip YAML frontmatter, knitr config noise, and bookdown markup.

    Code chunks are preserved (they are pedagogical content), but converted
    from ```{r ...} to plain ```r so the LLM sees clean code.
    """
    text = YAML_BLOCK_RE.sub("", raw, count=1)

    def chunk_replace(match: re.Match) -> str:
        body = match.group(1)
        if "include_graphics" in body or "opts_chunk$set" in body:
            return ""
        body = INCLUDE_GRAPHICS_RE.sub("", body)
        return f"```r\n{body.strip()}\n```"

    text = KNITR_CHUNK_RE.sub(chunk_replace, text)
    text = OPTS_CHUNK_RE.sub("", text)
    text = BOOKDOWN_REF_RE.sub("", text)
    # Collapse 3+ blank lines down to 2.
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def parse_filename(filename: str) -> tuple[str, str]:
    """Extract chapter and section from filenames like '02.05_Vector_Subsetting.Rmd'."""
    stem = Path(filename).stem
    m = re.match(r"(\d+)\.(\d+)_(.+)", stem)
    if not m:
        return ("?", stem.replace("_", " "))
    chapter, section, title = m.groups()
    return (f"{chapter}", f"{int(section)} {title.replace('_', ' ')}")


def split_into_sections(text: str) -> list[tuple[str, str]]:
    """Split cleaned markdown by H1/H2 headings.

    Returns list of (heading, body) pairs. Content before the first heading is
    attached to a synthetic 'Preamble' section.
    """
    sections: list[tuple[str, str]] = []
    matches = list(HEADING_RE.finditer(text))

    # Filter to H1/H2 only.
    matches = [m for m in matches if len(m.group(1)) <= 2]

    if not matches:
        return [("Preamble", text)]

    # Preamble: text before the first heading.
    if matches[0].start() > 0:
        preamble = text[: matches[0].start()].strip()
        if preamble:
            sections.append(("Preamble", preamble))

    for i, m in enumerate(matches):
        heading = m.group(2).strip()
        body_start = m.end()
        body_end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[body_start:body_end].strip()
        if body:
            sections.append((heading, body))

    return sections


def split_long_section(body: str, target: int, overlap: int) -> list[str]:
    """Split a long section at paragraph boundaries with overlap."""
    if len(body) <= target:
        return [body]

    paragraphs = body.split("\n\n")
    chunks: list[str] = []
    current = ""

    for para in paragraphs:
        if not current:
            current = para
        elif len(current) + len(para) + 2 <= target:
            current = f"{current}\n\n{para}"
        else:
            chunks.append(current)
            # Start next chunk with the tail of the previous one for context.
            tail = current[-overlap:] if overlap > 0 else ""
            current = f"{tail}\n\n{para}" if tail else para

    if current:
        chunks.append(current)

    return chunks


def chunk_file(path: Path) -> list[Chunk]:
    raw = path.read_text(encoding="utf-8")
    cleaned = clean_rmd(raw)
    chapter, file_section_title = parse_filename(path.name)

    out: list[Chunk] = []
    sections = split_into_sections(cleaned)

    for sec_heading, sec_body in sections:
        # Use the file's section title as a fallback if heading is just 'Preamble'.
        title = sec_heading if sec_heading != "Preamble" else file_section_title
        pieces = split_long_section(sec_body, CHUNK_TARGET_CHARS, CHUNK_OVERLAP_CHARS)
        for i, piece in enumerate(pieces):
            if len(piece) < CHUNK_MIN_CHARS:
                continue
            chunk_id = f"{path.stem}::{title[:40].replace(' ', '_')}::{i}"
            # Prefix the text with a heading line so the embedding captures it.
            text = f"# {title}\n\n{piece}"
            out.append(
                Chunk(
                    chunk_id=chunk_id,
                    source_file=path.name,
                    chapter=chapter,
                    section_title=title,
                    text=text,
                )
            )

    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        required=True,
        help="Path to r02pro_source directory containing .Rmd files",
    )
    parser.add_argument(
        "--out",
        default="chunks.json",
        help="Output path for chunks.json",
    )
    args = parser.parse_args()

    source_dir = Path(args.source).expanduser().resolve()
    if not source_dir.is_dir():
        raise SystemExit(f"Source directory not found: {source_dir}")

    rmd_files = sorted(source_dir.glob("*.Rmd"))
    rmd_files = [
        p
        for p in rmd_files
        if p.name not in SKIP_FILENAMES
        and not any(p.name.startswith(prefix) for prefix in SKIP_PREFIXES)
    ]

    print(f"Found {len(rmd_files)} content .Rmd files in {source_dir}")

    all_chunks: list[Chunk] = []
    for path in rmd_files:
        try:
            file_chunks = chunk_file(path)
        except Exception as e:
            print(f"  skip {path.name}: {e}")
            continue
        all_chunks.extend(file_chunks)
        print(f"  {path.name}: {len(file_chunks)} chunks")

    out_path = Path(args.out)
    out_path.write_text(
        json.dumps([asdict(c) for c in all_chunks], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    total_chars = sum(len(c.text) for c in all_chunks)
    print()
    print(f"Wrote {len(all_chunks)} chunks ({total_chars:,} chars) to {out_path}")


if __name__ == "__main__":
    main()
