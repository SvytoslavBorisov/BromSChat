from __future__ import annotations

import asyncio
import json
import textwrap
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, List, Sequence

from langchain_core.output_parsers import PydanticOutputParser

from application_context import ApplicationContext
from memory_extractor import ExtractedNote, MemoryExtractionResult, _filter_notes
from memory_store import MemoryNote


@dataclass
class MemoryPipelineResult:
    saved: int
    attempted: int
    debug_message: str
    raw_output: str
    parsed_ok: bool
    repaired: bool
    events: list[dict[str, Any]] = field(default_factory=list)
    filter_reason: str | None = None


async def run_memory_pipeline(
    ctx: ApplicationContext,
    *,
    user_id: int,
    user_text: str,
    extractor_chain,
    extractor_parser: PydanticOutputParser,
    repair_chain,
    validator_chain,
    validator_timeout: float = 8.0,
    embed_func: Callable[[str], Awaitable[List[float]]],
) -> MemoryPipelineResult:

    events: list[dict[str, Any]] = []

    def is_user_fact(text: str) -> bool:
        return (text or "").lower().startswith(("пользователь", "пользователя", "пользователю"))

    def contains_pii(text: str) -> bool:
        # Heuristic filters to drop secrets/PII before embedding/saving
        if not text:
            return False
        lowered = text.lower()
        if "sk-" in lowered:
            return True
        if "api_key" in lowered or "token" in lowered or "secret" in lowered:
            return True
        # 16+ digits (cards/tokens) or email-like strings
        digits = [ch for ch in text if ch.isdigit()]
        if len(digits) >= 16:
            return True
        if "@" in text and any(ch == "." for ch in text.split("@", 1)[-1]):
            return True
        return False

    def note_event(note: MemoryNote, status: str, info: dict[str, Any]):
        events.append({
            "text": note.text,
            "status": status,
            **info,
        })

    text = (user_text or "").strip()
    if not text:
        msg = "[MEMORY] filter=empty; result=SKIPPED"
        ctx.logger.info(json.dumps({"stage": "memory", "result": "skipped", "reason": "empty"}, ensure_ascii=False))
        return MemoryPipelineResult(0, 0, msg, "", False, False, events, "empty")
    if text.startswith("/"):
        msg = "[MEMORY] filter=command; result=SKIPPED"
        ctx.logger.info(json.dumps({"stage": "memory", "result": "skipped", "reason": "command"}, ensure_ascii=False))
        return MemoryPipelineResult(0, 0, msg, "", False, False, events, "command")

    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        msg = "[MEMORY] filter=no_letters; result=SKIPPED"
        ctx.logger.info(json.dumps({"stage": "memory", "result": "skipped", "reason": "no_letters"}, ensure_ascii=False))
        return MemoryPipelineResult(0, 0, msg, "", False, False, events, "no_letters")

    raw = ""
    parsed_notes: Sequence[ExtractedNote] = []
    parsed_ok = False
    repaired = False

    try:
        raw = await asyncio.to_thread(extractor_chain.invoke, {"user_text": text})
        parsed = extractor_parser.parse(raw)
        parsed_ok = True
    except Exception:
        if repair_chain is not None:
            try:
                repaired = True
                fixed = await asyncio.to_thread(repair_chain.invoke, {"text": raw or text})
                parsed = extractor_parser.parse(fixed)
                parsed_ok = True
            except Exception:
                parsed = MemoryExtractionResult(notes=[])
                parsed_ok = False
        else:
            parsed = MemoryExtractionResult(notes=[])
            parsed_ok = False

    parsed_notes = _filter_notes(parsed.notes)

    now = int(time.time())
    memory_notes: List[MemoryNote] = []
    for n in parsed_notes:
        decision = "unknown"
        try:
            raw_val = await asyncio.wait_for(asyncio.to_thread(validator_chain.invoke, {"fact": n.text}), timeout=validator_timeout)
            decision = str(raw_val).strip().upper()
        except Exception as e:
            ctx.logger.info(json.dumps({"stage": "memory", "result": "validator_error", "error": str(e)}, ensure_ascii=False))
            decision = "ERROR"

        if decision != "YES" and is_user_fact(n.text):
            decision = "YES"

        if decision != "YES":
            note_event(
                MemoryNote(text=n.text, embedding=[], saved_at=now, ttl_days=n.ttl_days, importance=n.importance),
                "skipped_validator",
                {"decision": decision},
            )
            continue

        if contains_pii(n.text):
            note_event(
                MemoryNote(text=n.text, embedding=[], saved_at=now, ttl_days=n.ttl_days, importance=n.importance),
                "skipped_pii",
                {},
            )
            continue

        vec = await embed_func(n.text)
        memory_notes.append(
            MemoryNote(
                text=n.text,
                embedding=vec,
                saved_at=now,
                ttl_days=n.ttl_days,
                importance=n.importance,
                updated_at=now,
            )
        )

    saved_count = 0
    if memory_notes:
        ctx.memory_store.add_memories(user_id, memory_notes, reporter=note_event)
        saved_count = sum(1 for e in events if e.get("status") in {"saved", "merged_existing"})

    attempt_count = len(memory_notes)

    dbg_lines = []
    dbg_lines.append(f"filter=OK")
    raw_snip = textwrap.shorten(raw or "<empty>", width=160, placeholder="…")
    dbg_lines.append(f"extractor_raw={raw_snip}")
    if parsed_ok:
        dbg_lines.append("validation=ok" + (" (repair)" if repaired else ""))
    else:
        dbg_lines.append("validation=fail")

    for ev in events:
        imp = ev.get("importance")
        ttl = ev.get("ttl_days")
        desc_parts = [ev.get("status", "?")]
        if imp is not None:
            desc_parts.append(f"imp={imp:.2f}")
        if ttl is not None:
            desc_parts.append(f"ttl={ttl}")
        dbg_lines.append(f"note: {textwrap.shorten(ev.get('text', ''), width=60, placeholder='…')} -> " + ", ".join(desc_parts))

    result_label = "SAVED" if saved_count else "SKIPPED"
    reason = "dedupe" if attempt_count and not saved_count else ("parsed=0" if not attempt_count else "")
    dbg_lines.append(f"result={result_label}" + (f" ({reason})" if reason else ""))

    debug_message = "[MEMORY] " + " | ".join(dbg_lines)

    ctx.logger.info(
        json.dumps(
            {
                "stage": "memory",
                "user_id": user_id,
                "filter": "ok",
                "raw": raw,
                "parsed_ok": parsed_ok,
                "repaired": repaired,
                "attempted": attempt_count,
                "saved": saved_count,
                "events": events,
            },
            ensure_ascii=False,
        )
    )

    return MemoryPipelineResult(
        saved=saved_count,
        attempted=attempt_count,
        debug_message=debug_message,
        raw_output=raw,
        parsed_ok=parsed_ok,
        repaired=repaired,
        events=events,
    )
