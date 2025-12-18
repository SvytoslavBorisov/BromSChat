# memory_extractor.py
from __future__ import annotations

from dataclasses import dataclass
from typing import List

from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field


EXTRACT_SYSTEM = """\
Ты — модуль долговременной памяти чат-бота.

Ты видишь ТОЛЬКО одно сообщение пользователя и должен вернуть 0..3 заметки о пользователе.
Если в сообщении несколько фактов, верни ОТДЕЛЬНУЮ заметку для каждого факта (не объединяй).

ЖЁСТКИЕ ПРАВИЛА (важно):
1) Запоминай ТОЛЬКО факты/предпочтения ПОЛЬЗОВАТЕЛЯ.
2) НИКОГДА не запоминай:
   - приветствия/пустые реплики: "привет", "здравствуйте", "ок", "спасибо", "понятно", "лол"
   - вопросы пользователя
   - любые утверждения/вопросы ПРО БОТА: "ты вежливый", "как тебя зовут", "ты тупой", "ты умный" и т.п.
   - разовые события: "сегодня матч", "я сейчас иду..."
   - секреты: пароли, токены, ключи, номера карт, точные адреса, мед.данные

3) ОБЯЗАТЕЛЬНО запоминай, если пользователь явно сообщает о себе:
   - имя/самоидентификация: "меня зовут ...", "я ... (имя)"
   - устойчивые факты: "я студент", "я из ..."
    - предпочтения: "я люблю чай", "мой любимый цвет ...", "мне нравится футбол"
    - предпочтение языка общения, если пользователь просит отвечать на конкретном языке: "отвечай по-немецки", "пиши только на английском" — конвертируй в факт вида "Пользователь хочет, чтобы ему отвечали на немецком." (или другом языке)
    - стиль/тон/форма ответов, если пользователь просит вести себя определённо: "будь злым", "будь саркастичным", "отвечай только одной буквой", "описывай броски смешно" — запомни как факт о предпочтении стиля общения
4) Не выдумывай данные: если имя/город/любой факт не сказан, не пиши заглушки вроде Unknown/Неизвестно и просто верни пустой список заметок.

Качество заметок:
- Пиши по-русски.
- 1 заметка = 1 факт. Несколько фактов в одном сообщении → несколько заметок.
- Формат заметки: нейтральная фраза про пользователя, например:
  "Пользователя зовут Слава."
  "Пользователь любит чай."
  "Пользователю нравится футбол."

Формат ответа: ТОЛЬКО JSON (никакого текста вокруг).

Схема:
{{
  "notes": [
    {{"text":"заметка 4..120 символов", "importance":0.0-1.0, "ttl_days":30-3650}}
  ]
}}

Подсказки по ttl:
- имя/личность: ttl_days=3650, importance>=0.9
- предпочтения: ttl_days=365..730, importance=0.5..0.8
"""

EXTRACT_USER = """\
Сообщение пользователя:
{user_text}

Верни JSON строго по схеме.
"""

REPAIR_SYSTEM = """\
Тебе дан текст, который должен быть JSON, но может быть сломан.

Верни ВАЛИДНЫЙ JSON строго по схеме:
{{"notes":[{{"text":"...", "importance":0.0-1.0, "ttl_days":30-3650}}]}}

Если нечего сохранять: {{"notes": []}}
Никакого текста кроме JSON.
"""

REPAIR_USER = """\
Текст:
{text}
"""


class ExtractedMemory(BaseModel):
    text: str = Field(..., min_length=4, max_length=280)
    importance: float = Field(..., ge=0.0, le=1.0)
    ttl_days: int = Field(..., ge=30, le=3650)


class MemoryExtractionResult(BaseModel):
    notes: List[ExtractedMemory] = Field(default_factory=list)


@dataclass
class ExtractedNote:
    text: str
    importance: float
    ttl_days: int


def build_output_parser() -> PydanticOutputParser:
    return PydanticOutputParser(pydantic_object=MemoryExtractionResult)



def _filter_notes(notes: List[ExtractedMemory]) -> List[ExtractedNote]:
    out: List[ExtractedNote] = []
    for n in notes:
        text = (n.text or "").strip()
        lower_text = text.lower()
        # Drop placeholder/unknown facts that overwrite real data but don't add value.
        if "unknown" in lower_text or "неизвест" in lower_text:
            continue
        letters = [ch for ch in text if ch.isalpha()]
        has_cyr = any("А" <= ch <= "я" or ch in ("Ё", "ё") for ch in letters)
        has_lat = any("A" <= ch <= "Z" or "a" <= ch <= "z" for ch in letters)
        if has_lat and not has_cyr:
            continue
        # Keep only statements that clearly refer to the user to avoid saving jokes/off-topic text.
        if not text.lower().startswith(("пользователь", "пользователя", "пользователю")):
            continue
        out.append(ExtractedNote(text=text, importance=float(n.importance), ttl_days=int(n.ttl_days)))
        if len(out) >= 3:
            break
    return out


def parse_notes(raw: str, parser: PydanticOutputParser, repair_chain=None) -> List[ExtractedNote]:
    def _parse(text: str) -> List[ExtractedNote]:
        parsed = parser.parse(text)
        return _filter_notes(parsed.notes)

    try:
        return _parse(raw)
    except Exception:
        if repair_chain is None:
            return []
        try:
            fixed = repair_chain.invoke({"text": raw})
            return _parse(fixed)
        except Exception:
            return []
