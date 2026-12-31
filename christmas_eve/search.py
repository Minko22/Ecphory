"""Zero-GPU Chinese & English full-text search across chats, compacted originals, memories, notebooks & attachments."""
from __future__ import annotations

import json
import re
from typing import Any, Literal

from christmas_eve.storage import Storage

SearchScope = Literal["all", "chats", "memories", "notebooks"]
SearchSort = Literal["relevance", "time"]


def _split_query_terms(query: str) -> list[str]:
    clean = (query or "").strip()[:200]
    if not clean:
        return []
    parts = [p.strip() for p in re.split(r"\s+", clean) if p.strip()]
    # Preserve order, deduplicate case-insensitively
    out: list[str] = []
    seen: set[str] = set()
    for p in parts[:8]:
        low = p.lower()
        if low not in seen:
            seen.add(low)
            out.append(p)
    return out


def _matches_all_terms(text: str, terms_lower: list[str]) -> bool:
    if not text or not terms_lower:
        return False
    low = text.lower()
    return all(t in low for t in terms_lower)


def _build_snippet(text: str, terms: list[str], *, radius: int = 58, max_len: int = 180) -> tuple[str, list[list[int]]]:
    """
    Extract a focused plain-text snippet around the first matched term and compute
    character highlight ranges [[start, end], ...] relative to the snippet.
    """
    flat = re.sub(r"\s+", " ", (text or "")).strip()
    if not flat:
        return "", []
    low = flat.lower()
    first_pos = -1
    for t in terms:
        pos = low.find(t.lower())
        if pos >= 0 and (first_pos < 0 or pos < first_pos):
            first_pos = pos

    if first_pos < 0:
        snippet = flat[:max_len] + ("…" if len(flat) > max_len else "")
        return snippet, []

    start = max(0, first_pos - radius)
    end = min(len(flat), start + max_len)
    if end - start < max_len and start > 0:
        start = max(0, end - max_len)

    prefix = "…" if start > 0 else ""
    suffix = "…" if end < len(flat) else ""
    snippet = prefix + flat[start:end] + suffix

    # Find highlight intervals inside snippet
    snip_low = snippet.lower()
    raw_spans: list[tuple[int, int]] = []
    for t in terms:
        tl = t.lower()
        if not tl:
            continue
        cursor = 0
        while True:
            idx = snip_low.find(tl, cursor)
            if idx < 0:
                break
            raw_spans.append((idx, idx + len(tl)))
            cursor = idx + len(tl)
            if len(raw_spans) >= 24:
                break

    raw_spans.sort()
    merged: list[list[int]] = []
    for s, e in raw_spans:
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return snippet, merged


def _score_hit(text: str, query_lower: str, terms_lower: list[str], *, title_bonus: float = 0.0) -> float:
    low = (text or "").lower()
    score = title_bonus
    if query_lower in low:
        score += 4.0
    for t in terms_lower:
        cnt = low.count(t)
        score += min(3.0, 1.0 + 0.4 * cnt)
    return round(score, 3)


def search_all(
    storage: Storage,
    query: str,
    *,
    scope: SearchScope = "all",
    sort: SearchSort = "relevance",
    limit: int = 50,
    offset: int = 0,
) -> dict[str, Any]:
    """
    Search across ALL persisted user data in SQLite without calling any LLM or GPU:
    - Session titles
    - Messages (user & assistant, including compacted original messages!)
    - Persisted attachment text inside message metadata
    - Long-term memories (active & paused)
    - Notebooks (title, description, instructions)
    - Notebook sources (title, summary, full content)
    - Notebook notes (title, content)

    Queries live authoritative tables directly with exact total counts and deterministic pagination
    (zero artificial cap misreporting, zero duplicate/skipped items across pages, zero stale hits after delete).
    Reliably matches 1-char, 2-char, 3+-char Chinese, English, and mixed queries.
    """
    final_limit = max(1, min(200, int(limit)))
    final_offset = max(0, int(offset))
    terms = _split_query_terms(query)
    if not terms:
        return {
            "query": query,
            "scope": scope,
            "sort": sort,
            "total": 0,
            "offset": final_offset,
            "limit": final_limit,
            "has_more": False,
            "next_offset": None,
            "counts": {
                "sessions": 0,
                "messages": 0,
                "attachments": 0,
                "memories": 0,
                "notebooks": 0,
                "notebook_sources": 0,
                "notebook_notes": 0,
            },
            "results": [],
        }

    terms_lower = [t.lower() for t in terms]
    query_lower = " ".join(terms_lower)

    # Build SQL INSTR(LOWER(col), ?) WHERE clause for fast SQLite-side filtering
    def _sql_all_terms(col_expr: str) -> tuple[str, list[str]]:
        clauses = [f"INSTR(LOWER({col_expr}), ?) > 0" for _ in terms_lower]
        return " AND ".join(clauses), list(terms_lower)

    hits: list[dict[str, Any]] = []

    with storage._tx() as conn:
        # 1. Chats: session titles, messages (including compacted originals), and attachment texts
        if scope in ("all", "chats"):
            # Build map of compacted message IDs so search results clearly badge compacted originals
            compacted_ids: set[str] = set()
            if conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='session_compactions'"
            ).fetchone():
                for crow in conn.execute(
                    "SELECT covered_message_ids_json FROM session_compactions WHERE status = 'active'"
                ).fetchall():
                    try:
                        compacted_ids.update(json.loads(crow["covered_message_ids_json"] or "[]"))
                    except Exception:
                        pass

            # 1a. Session titles (unbounded exact matching for true total count & pagination)
            w_sql, w_args = _sql_all_terms("title")
            s_rows = conn.execute(
                f"SELECT id, title, notebook_id, updated_at FROM sessions WHERE {w_sql} ORDER BY updated_at DESC, id ASC",
                (*w_args,),
            ).fetchall()
            for r in s_rows:
                snip, spans = _build_snippet(r["title"], terms)
                hits.append(
                    {
                        "type": "session",
                        "category": "sessions",
                        "id": r["id"],
                        "session_id": r["id"],
                        "notebook_id": r["notebook_id"],
                        "title": r["title"],
                        "snippet": snip,
                        "highlights": spans,
                        "timestamp": r["updated_at"],
                        "score": _score_hit(r["title"], query_lower, terms_lower, title_bonus=3.0),
                    }
                )

            # 1b. Messages (searches ALL messages in DB without artificial per-group truncation!)
            w_sql, w_args = _sql_all_terms("m.content")
            m_rows = conn.execute(
                f"""
                SELECT m.id, m.session_id, m.role, m.content, m.created_at, s.title AS session_title, s.notebook_id
                FROM messages m
                JOIN sessions s ON s.id = m.session_id
                WHERE {w_sql}
                ORDER BY m.created_at DESC, m.id ASC
                """,
                (*w_args,),
            ).fetchall()
            for r in m_rows:
                snip, spans = _build_snippet(r["content"], terms)
                hits.append(
                    {
                        "type": "message",
                        "category": "messages",
                        "id": r["id"],
                        "session_id": r["session_id"],
                        "message_id": r["id"],
                        "notebook_id": r["notebook_id"],
                        "role": r["role"],
                        "is_compacted": r["id"] in compacted_ids,
                        "title": r["session_title"] or "未命名对话",
                        "snippet": snip,
                        "highlights": spans,
                        "timestamp": r["created_at"],
                        "score": _score_hit(r["content"], query_lower, terms_lower, title_bonus=1.0),
                    }
                )

            # 1c. Persisted attachment text inside messages.metadata_json
            w_sql, w_args = _sql_all_terms("m.metadata_json")
            a_rows = conn.execute(
                f"""
                SELECT m.id, m.session_id, m.metadata_json, m.created_at, s.title AS session_title, s.notebook_id
                FROM messages m
                JOIN sessions s ON s.id = m.session_id
                WHERE m.metadata_json LIKE '%"attachments"%' AND ({w_sql})
                ORDER BY m.created_at DESC, m.id ASC
                """,
                (*w_args,),
            ).fetchall()
            for r in a_rows:
                try:
                    meta = json.loads(r["metadata_json"] or "{}")
                except Exception:
                    continue
                atts = meta.get("attachments")
                if not isinstance(atts, list):
                    continue
                for att in atts:
                    if not isinstance(att, dict):
                        continue
                    att_name = str(att.get("name") or "附件")
                    att_text = str(att.get("context_text") or "")
                    combined = f"{att_name}\n{att_text}"
                    if not _matches_all_terms(combined, terms_lower):
                        continue
                    snip_source = att_text if _matches_all_terms(att_text, terms_lower) else f"{att_name} — {att_text}"
                    snip, spans = _build_snippet(snip_source, terms)
                    hits.append(
                        {
                            "type": "attachment",
                            "category": "attachments",
                            "id": f"{r['id']}:{att.get('id') or att_name}",
                            "session_id": r["session_id"],
                            "message_id": r["id"],
                            "notebook_id": r["notebook_id"],
                            "attachment_name": att_name,
                            "title": f"{att_name}（{r['session_title'] or '对话附件'}）",
                            "snippet": snip,
                            "highlights": spans,
                            "timestamp": r["created_at"],
                            "score": _score_hit(combined, query_lower, terms_lower, title_bonus=1.5),
                        }
                    )

        # 2. Long-term memories
        if scope in ("all", "memories"):
            col_expr = "content || ' ' || scope || ' ' || source_note"
            w_sql, w_args = _sql_all_terms(col_expr)
            mem_rows = conn.execute(
                f"SELECT id, content, category, scope, enabled, updated_at FROM memories WHERE {w_sql} ORDER BY updated_at DESC, id ASC",
                (*w_args,),
            ).fetchall()
            for r in mem_rows:
                snip, spans = _build_snippet(r["content"], terms)
                hits.append(
                    {
                        "type": "memory",
                        "category": "memories",
                        "id": r["id"],
                        "memory_id": r["id"],
                        "memory_category": r["category"],
                        "memory_scope": r["scope"],
                        "enabled": bool(r["enabled"]),
                        "title": f"长期记忆 · {r['scope']}",
                        "snippet": snip,
                        "highlights": spans,
                        "timestamp": r["updated_at"],
                        "score": _score_hit(
                            f"{r['content']} {r['scope']}",
                            query_lower,
                            terms_lower,
                            title_bonus=2.2 if r["enabled"] else 1.0,
                        ),
                    }
                )

        # 3. Notebooks, Notebook Sources & Notebook Notes
        if scope in ("all", "notebooks"):
            col_nb = "title || ' ' || description || ' ' || instructions"
            w_sql, w_args = _sql_all_terms(col_nb)
            nb_rows = conn.execute(
                f"SELECT id, title, description, updated_at FROM notebooks WHERE {w_sql} ORDER BY updated_at DESC, id ASC",
                (*w_args,),
            ).fetchall()
            for r in nb_rows:
                desc = r["description"] or ""
                body = desc if _matches_all_terms(desc, terms_lower) else f"{r['title']} — {desc}".strip(" —")
                snip, spans = _build_snippet(body, terms)
                hits.append(
                    {
                        "type": "notebook",
                        "category": "notebooks",
                        "id": r["id"],
                        "notebook_id": r["id"],
                        "title": r["title"],
                        "snippet": snip,
                        "highlights": spans,
                        "timestamp": r["updated_at"],
                        "score": _score_hit(f"{r['title']} {r['description']}", query_lower, terms_lower, title_bonus=2.8),
                    }
                )

            col_src = "s.title || ' ' || s.summary || ' ' || s.content"
            w_sql, w_args = _sql_all_terms(col_src)
            src_rows = conn.execute(
                f"""
                SELECT s.id, s.notebook_id, s.title, s.content, s.updated_at, n.title AS notebook_title
                FROM notebook_sources s
                JOIN notebooks n ON n.id = s.notebook_id
                WHERE {w_sql}
                ORDER BY s.updated_at DESC, s.id ASC
                """,
                (*w_args,),
            ).fetchall()
            for r in src_rows:
                content_s = r["content"] or ""
                snip_source = content_s if _matches_all_terms(content_s, terms_lower) else f"{r['title']} — {content_s}".strip(" —")
                snip, spans = _build_snippet(snip_source, terms)
                hits.append(
                    {
                        "type": "notebook_source",
                        "category": "notebook_sources",
                        "id": r["id"],
                        "notebook_id": r["notebook_id"],
                        "source_id": r["id"],
                        "notebook_title": r["notebook_title"],
                        "title": f"{r['title']} · {r['notebook_title']}",
                        "snippet": snip,
                        "highlights": spans,
                        "timestamp": r["updated_at"],
                        "score": _score_hit(f"{r['title']} {r['content']}", query_lower, terms_lower, title_bonus=1.8),
                    }
                )

            col_note = "nt.title || ' ' || nt.content"
            w_sql, w_args = _sql_all_terms(col_note)
            note_rows = conn.execute(
                f"""
                SELECT nt.id, nt.notebook_id, nt.title, nt.content, nt.updated_at, n.title AS notebook_title
                FROM notebook_notes nt
                JOIN notebooks n ON n.id = nt.notebook_id
                WHERE {w_sql}
                ORDER BY nt.updated_at DESC, nt.id ASC
                """,
                (*w_args,),
            ).fetchall()
            for r in note_rows:
                content_n = r["content"] or ""
                snip_source = content_n if _matches_all_terms(content_n, terms_lower) else f"{r['title']} — {content_n}".strip(" —")
                snip, spans = _build_snippet(snip_source, terms)
                hits.append(
                    {
                        "type": "notebook_note",
                        "category": "notebook_notes",
                        "id": r["id"],
                        "notebook_id": r["notebook_id"],
                        "note_id": r["id"],
                        "notebook_title": r["notebook_title"],
                        "title": f"笔记 · {r['title']}（{r['notebook_title']}）",
                        "snippet": snip,
                        "highlights": spans,
                        "timestamp": r["updated_at"],
                        "score": _score_hit(f"{r['title']} {r['content']}", query_lower, terms_lower, title_bonus=2.0),
                    }
                )

    # Deterministic tie-breaker sort guarantees zero duplicates or skipped rows across paginated slices!
    if sort == "time":
        hits.sort(
            key=lambda h: (h.get("timestamp") or "", h.get("score") or 0.0, h.get("type") or "", h.get("id") or ""),
            reverse=True,
        )
    else:
        hits.sort(
            key=lambda h: (h.get("score") or 0.0, h.get("timestamp") or "", h.get("type") or "", h.get("id") or ""),
            reverse=True,
        )

    counts = {
        "sessions": 0,
        "messages": 0,
        "attachments": 0,
        "memories": 0,
        "notebooks": 0,
        "notebook_sources": 0,
        "notebook_notes": 0,
    }
    for h in hits:
        cat = h.get("category")
        if cat in counts:
            counts[cat] += 1

    total = len(hits)
    page = hits[final_offset : final_offset + final_limit]
    has_more = (final_offset + len(page)) < total
    return {
        "query": query,
        "terms": terms,
        "scope": scope,
        "sort": sort,
        "total": total,
        "offset": final_offset,
        "limit": final_limit,
        "has_more": has_more,
        "next_offset": (final_offset + len(page)) if has_more else None,
        "counts": counts,
        "results": page,
    }
