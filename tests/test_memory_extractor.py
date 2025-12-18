import json

import pytest

from memory_extractor import build_output_parser, parse_notes


def test_parse_valid_json():
    parser = build_output_parser()
    payload = {
        "notes": [
            {"text": "Пользователь любит чай.", "importance": 0.7, "ttl_days": 400},
            {"text": "Пользователь живёт в Москве.", "importance": 0.9, "ttl_days": 3650},
        ]
    }
    result = parse_notes(json.dumps(payload), parser)
    assert len(result) == 2
    assert result[0].text == "Пользователь любит чай."
    assert 0.0 <= result[0].importance <= 1.0
    assert 30 <= result[0].ttl_days <= 3650


def test_parse_invalid_json():
    parser = build_output_parser()
    assert parse_notes("not a json", parser) == []
    assert parse_notes(json.dumps({"notes": "oops"}), parser) == []


def test_parse_filters_latin_only():
    parser = build_output_parser()
    payload = {"notes": [{"text": "User likes tea.", "importance": 0.5, "ttl_days": 300}]}
    assert parse_notes(json.dumps(payload), parser) == []


def test_parse_truncates_to_three_notes():
    parser = build_output_parser()
    payload = {"notes": [{"text": f"Заметка {i}", "importance": 0.5, "ttl_days": 365} for i in range(5)]}
    result = parse_notes(json.dumps(payload), parser)
    assert len(result) == 3


def test_parse_skips_unknown_placeholders():
    parser = build_output_parser()
    payload = {
        "notes": [
            {"text": "Пользователя зовут Unknown.", "importance": 0.9, "ttl_days": 3650},
            {"text": "Пользователя зовут Слава.", "importance": 0.9, "ttl_days": 3650},
        ]
    }
    result = parse_notes(json.dumps(payload), parser)
    assert len(result) == 1
    assert result[0].text == "Пользователя зовут Слава."
