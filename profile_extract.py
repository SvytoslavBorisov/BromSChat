# profile_extract.py
from __future__ import annotations

import re
from typing import Any


def extract_profile_updates(text: str) -> dict[str, Any]:
    t = text.strip()
    updates: dict[str, Any] = {}

    # Имя
    m = re.search(
        r"(?:меня зовут|зови меня|я\s*—|я\s*-)\s*([А-Яа-яЁёA-Za-z][\w\- ]{0,40})",
        t,
        re.IGNORECASE,
    )
    if m:
        name = m.group(1).strip()
        if 2 <= len(name) <= 42 and not re.search(
            r"\b(плохо|нормально|хорошо|привет|здравствуй|готов)\b",
            name,
            re.IGNORECASE,
        ):
            updates["name"] = name

    # Город
    m = re.search(r"(?:я из|живу в)\s*([А-Яа-яЁёA-Za-z][\w\- ,.]{1,60})", t, re.IGNORECASE)
    if m:
        city = m.group(1).strip(" .")
        if 2 <= len(city) <= 64:
            updates["city"] = city

    # Род занятий
    m = re.search(r"(?:я работаю|я учусь|я студент|я занимаюсь)\s*(.+)$", t, re.IGNORECASE)
    if m:
        occ = (m.group(0) or "").strip()
        if 5 <= len(occ) <= 120:
            updates["occupation"] = occ

    # Интересы
    interests: list[str] = []
    m = re.search(r"(?:мне нравится|я люблю|интересуюсь)\s+(.+)$", t, re.IGNORECASE)
    if m:
        chunk = (m.group(1) or "").strip().strip(".")
        if 2 <= len(chunk) <= 120:
            parts = [p.strip() for p in chunk.split(",")]
            interests.extend([p for p in parts if 2 <= len(p) <= 60])

    if interests:
        updates["interests"] = interests

    # Предпочтения
    prefs: list[str] = []
    if re.search(r"\b(пиши|отвечай)\b.*\bкоротк", t, re.IGNORECASE):
        prefs.append("короткие ответы")
    if re.search(r"\b(пиши|отвечай)\b.*\bподробн", t, re.IGNORECASE):
        prefs.append("подробные ответы")
    if re.search(r"\bбез\b.*\bсмайл", t, re.IGNORECASE):
        prefs.append("без смайлов")

    if prefs:
        updates["preferences"] = prefs

    return updates


def merge_profile(profile: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = dict(profile)

    for k, v in updates.items():
        if k in ("interests", "preferences") and isinstance(v, list):
            prev = merged.get(k, [])
            if not isinstance(prev, list):
                prev = []
            new_list = list(prev)
            for item in v:
                if item and item not in new_list:
                    new_list.append(item)
            merged[k] = new_list
        else:
            merged[k] = v

    return merged
