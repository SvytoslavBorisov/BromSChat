import pytest

from chains.router_chain import IntentResult, build_intent_parser, parse_intent


class DummyRepair:
    def __init__(self, fixed: str):
        self.fixed = fixed

    def invoke(self, payload):  # noqa: D401
        return self.fixed


def test_parse_intent_valid_json():
    parser = build_intent_parser()
    raw = '{"intent": "start"}'
    result = parse_intent(raw, parser)
    assert isinstance(result, IntentResult)
    assert result.intent == "start"


def test_parse_intent_invalid_no_repair():
    parser = build_intent_parser()
    assert parse_intent("not json", parser) is None


def test_parse_intent_invalid_with_repair():
    parser = build_intent_parser()
    repair = DummyRepair('{"intent": "stop"}')
    result = parse_intent("broken", parser, repair)
    assert isinstance(result, IntentResult)
    assert result.intent == "stop"
