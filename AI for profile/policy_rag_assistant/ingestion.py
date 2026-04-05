from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path


DATA_DIR = Path(__file__).resolve().parent / "data"
DOCS_DIR = DATA_DIR / "docs"


@dataclass
class Chunk:
    chunk_id: str
    document: str
    section: str
    text: str


def _flush_chunk(
    chunks: list[Chunk],
    buffer: list[str],
    document: str,
    section: str,
    counter: int,
) -> int:
    text = " ".join(line.strip() for line in buffer if line.strip()).strip()
    if text:
        chunks.append(
            Chunk(
                chunk_id=f"{document.lower().replace(' ', '-')}-{counter}",
                document=document,
                section=section,
                text=text,
            )
        )
        counter += 1
    buffer.clear()
    return counter


def chunk_markdown_document(path: Path) -> list[Chunk]:
    document = path.stem.replace("_", " ").title()
    section = "Overview"
    counter = 1
    buffer: list[str] = []
    chunks: list[Chunk] = []

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            counter = _flush_chunk(chunks, buffer, document, section, counter)
            continue
        if line.startswith("#"):
            counter = _flush_chunk(chunks, buffer, document, section, counter)
            section = line.lstrip("#").strip()
            continue
        buffer.append(line)

    _flush_chunk(chunks, buffer, document, section, counter)
    return chunks


def build_chunk_corpus() -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(DOCS_DIR.glob("*.md")):
        chunks.extend(chunk_markdown_document(path))
    return chunks


def chunks_as_dicts(chunks: list[Chunk]) -> list[dict[str, str]]:
    return [asdict(chunk) for chunk in chunks]

