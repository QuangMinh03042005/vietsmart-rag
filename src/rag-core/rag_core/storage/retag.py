"""Backfill nhãn đa nhãn cho chunk đã có trong SQLite mà không embed lại vector.

Chi tiết: docs/rag-core/tagger.md
"""

import json
import logging
import sqlite3
import time
from dataclasses import dataclass

from rag_core.search.tagger import TaggerError, TaggerLike
from rag_core.storage.models import TagTargetRow, parse_tags_json
from rag_core.storage.store import Store

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class RetagStats:
    total_chunks: int
    updated_chunks: int
    tagged_chunks: int
    elapsed_s: float


def _load_targets(conn: sqlite3.Connection, *, only_untagged: bool) -> list[TagTargetRow]:
    rows = conn.execute(
        """
        SELECT c.id, d.title, c.section_path, c.text, c.tags_json
        FROM chunks c
        JOIN documents d ON d.id = c.document_id
        ORDER BY d.created_at, c.document_id, c.ordinal
        """
    ).fetchall()
    targets: list[TagTargetRow] = []
    for row in rows:
        tags = parse_tags_json(row["tags_json"])
        if only_untagged and tags:
            continue
        targets.append(
            TagTargetRow(
                id=row["id"],
                title=row["title"],
                section_path=row["section_path"],
                text=row["text"],
                tags=tags,
            )
        )
    return targets


def retag_store(
    store: Store,
    tagger: TaggerLike,
    *,
    batch_size: int = 64,
    only_untagged: bool = False,
) -> RetagStats:
    """Gán nhãn lại các chunk trong DB qua tagger theo lô; fail-fast nếu tagger lỗi."""
    started = time.perf_counter()
    conn = sqlite3.connect(store.path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA busy_timeout = 5000")
    try:
        targets = _load_targets(conn, only_untagged=only_untagged)
        if not targets:
            return RetagStats(0, 0, 0, round(time.perf_counter() - started, 3))
        size = max(1, batch_size)
        updates: list[tuple[str, str]] = []
        tagged_count = 0
        for start in range(0, len(targets), size):
            batch = targets[start : start + size]
            items = [
                {
                    "text": target.text,
                    "title": target.title,
                    "section_path": target.section_path,
                    "chunk_id": target.id,
                }
                for target in batch
            ]
            tag_lists = tagger.tag_batch(items)
            if len(tag_lists) != len(batch):
                raise TaggerError(f"Tagger trả {len(tag_lists)} kết quả cho lô {len(batch)} chunk")
            for target, tags in zip(batch, tag_lists, strict=True):
                if tags:
                    tagged_count += 1
                updates.append((json.dumps(list(tags), ensure_ascii=False), target.id))
        with conn:
            conn.executemany("UPDATE chunks SET tags_json = ? WHERE id = ?", updates)
    finally:
        conn.close()
    elapsed = round(time.perf_counter() - started, 3)
    logger.info(
        "retag total=%d updated=%d tagged=%d only_untagged=%s %.2fs",
        len(targets),
        len(updates),
        tagged_count,
        only_untagged,
        elapsed,
    )
    return RetagStats(len(targets), len(updates), tagged_count, elapsed)
