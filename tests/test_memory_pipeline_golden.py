import json
import logging
from types import SimpleNamespace
from typing import cast

import pytest

from application_context import ApplicationContext
from memory_extractor import build_output_parser
from memory_pipeline import run_memory_pipeline
from memory_store import JsonStateStore


class StubExtractorChain:
    def __init__(self, mapping):
        self.mapping = mapping

    def invoke(self, payload):
        text = payload.get("user_text", "")
        return self.mapping.get(text, json.dumps({"notes": []}))


class StubValidatorChain:
    def __init__(self, mapping):
        self.mapping = mapping

    def invoke(self, payload):
        fact = payload.get("fact", "")
        return self.mapping.get(fact, "NO")


async def _embed_stub(_: str):
    return [0.0, 0.0]


@pytest.mark.asyncio
async def test_memory_pipeline_golden(tmp_path):
    cases = [
        {"text": "Меня зовут Дима", "expect_save": True, "label": "name"},
        {"text": "Сегодня устал", "expect_save": False, "label": "skip"},
        {"text": "Я люблю жим", "expect_save": True, "label": "preference"},
        {"text": "Меня зовут Слава, я студент СГУ", "expect_save": True, "label": "multi"},
    ]

    extractor_outputs = {
        "Меня зовут Дима": json.dumps(
            {
                "notes": [
                    {"text": "Пользователя зовут Дима.", "importance": 0.95, "ttl_days": 3650},
                ]
            }
        ),
        "Сегодня устал": json.dumps(
            {
                "notes": [
                    {"text": "Пользователь сегодня устал.", "importance": 0.2, "ttl_days": 60},
                ]
            }
        ),
        "Я люблю жим": json.dumps(
            {
                "notes": [
                    {"text": "Пользователь любит жим.", "importance": 0.6, "ttl_days": 365},
                ]
            }
        ),
        "Меня зовут Слава, я студент СГУ": json.dumps(
            {
                "notes": [
                    {"text": "Пользователя зовут Слава.", "importance": 0.95, "ttl_days": 3650},
                    {"text": "Пользователь учится в СГУ.", "importance": 0.7, "ttl_days": 365},
                ]
            }
        ),
    }

    validator_decisions = {
        "Пользователя зовут Дима.": "YES",
        "Пользователь любит жим.": "YES",
        "Пользователь сегодня устал.": "NO",
        "Пользователя зовут Слава.": "YES",
        "Пользователь учится в СГУ.": "YES",
    }

    ctx = cast(
        ApplicationContext,
        SimpleNamespace(memory_store=JsonStateStore(tmp_path / "state"), logger=logging.getLogger("memory_golden_test")),
    )

    extractor_chain = StubExtractorChain(extractor_outputs)
    validator_chain = StubValidatorChain(validator_decisions)
    parser = build_output_parser()

    for idx, case in enumerate(cases, start=1):
        result = await run_memory_pipeline(
            ctx,
            user_id=idx,
            user_text=case["text"],
            extractor_chain=extractor_chain,
            extractor_parser=parser,
            repair_chain=None,
            validator_chain=validator_chain,
            embed_func=_embed_stub,
        )

        saved = result.saved > 0
        assert saved == case["expect_save"], f"'{case['text']}' expected save={case['expect_save']}"

        if case["expect_save"]:
            assert any(ev.get("status") in {"saved", "merged_existing"} for ev in result.events)
        else:
            assert any(ev.get("status") in {"skipped_validator"} for ev in result.events)

