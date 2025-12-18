import pytest

from chains.chat_chain import build_query_rewriter
from chains.router_chain import build_game_intent_chain, build_game_emoji_chain, build_game_reply_chain, parse_intent
from doc_ingest_service import DocIngestService
from memory_store import JsonStateStore, MemoryNote, GameSession


class DummyLLM:
    """Minimal stub LLM that returns predefined outputs."""

    def __init__(self, responses):
        self.responses = responses

    def invoke(self, payload, *args, **kwargs):
        key = ""
        if isinstance(payload, dict):
            key = payload.get("input") or payload.get("text") or payload.get("question") or ""
        elif isinstance(payload, list):
            key = "messages"
        return self.responses.get(key, self.responses.get("*", ""))

    def bind_tools(self, tools):
        return self


class FakeEmbeddings:
    def embed_documents(self, texts):
        return [self.embed_query(t) for t in texts]

    def embed_query(self, text):
        # simple deterministic vector based on length
        return [float(len(text)), 1.0]


def test_doc_qa_flow(tmp_path):
    embeddings = FakeEmbeddings()
    service = DocIngestService(tmp_path / "docs", embeddings)  # type: ignore[arg-type]

    src = tmp_path / "note.txt"
    src.write_text("это тестовый документ про бег", encoding="utf-8")

    ingest_info = service.ingest_file(user_id=1, file_path=src, chunk_size=50, chunk_overlap=0)
    assert ingest_info["chunks"] > 0

    llm = DummyLLM({"messages": "ответ по документу [note.txt-0]"})
    result = service.answer(user_id=1, query="бег", llm=llm, top_k=2)

    assert result is not None
    assert result["sources"]
    assert any(s.get("source") == "note.txt" for s in result["sources"])
    assert "ответ" in result["answer"]


def test_game_intent_and_emoji_chains():
    llm = DummyLLM({"text": "start", "*": "🎲"})
    game_intent_chain, parser, repair_chain = build_game_intent_chain(llm)  # type: ignore[arg-type]

    raw = game_intent_chain.invoke({"text": "давай играть", "active": False})
    intent = parse_intent(raw, parser, repair_chain)
    assert intent is not None
    assert intent.intent == "start"

    emoji_chain = build_game_emoji_chain(llm)  # type: ignore[arg-type]
    emoji = emoji_chain.invoke({"text": "футбол", "current": "🎲"})
    assert emoji in {"⚽", "🎲", "🏀", "🎯", "🎳", "🎰"}


def test_query_rewrite_chain():
    llm = DummyLLM({"input": "ключевой запрос"})
    chain = build_query_rewriter(llm)  # type: ignore[arg-type]
    rewritten = chain.invoke({"input": "как меня зовут"})
    assert "запрос" in rewritten or rewritten


def test_memory_half_life_and_dedupe(tmp_path):
    store = JsonStateStore(
        tmp_path / "state",
        dedupe_threshold=0.5,
        semantic_duplicate_threshold=0.4,
        half_life_days=1.0,
    )

    now_note = MemoryNote(text="факт A", embedding=[1.0, 0.0], saved_at=1, ttl_days=365, importance=0.1)
    dup_note = MemoryNote(text="факт A", embedding=[1.0, 0.0], saved_at=2, ttl_days=365, importance=0.9)

    store.add_memories(user_id=1, new_notes=[now_note, dup_note])
    st = store.load_user(1)
    assert len(st.memories) == 1
    assert st.memories[0].importance == pytest.approx(0.9)


def test_profile_merge_dedup_variations():
    from bot import merge_profile

    existing = ["Пользователя зовут Дима."]
    new_items = ["пользователя   зовут дима", "Пользователя зовут Дима!"]
    merged = merge_profile(existing, new_items)

    assert len(merged) == 1
    assert "Дима" in merged[0]


def test_game_session_phase_and_score(tmp_path):
    store = JsonStateStore(tmp_path / "state")
    game = GameSession(active=True, emoji="🎲", phase="waiting_user")
    store.save_user(1, [], [], game)

    loaded = store.load_user(1)
    assert loaded.game.phase == "waiting_user"

    # Simulate score update
    from bot import update_game_score

    update_game_score(loaded.game, "user_win")
    assert loaded.game.rounds_played == 1
    assert loaded.game.user_wins == 1
    assert loaded.game.streak_user == 1
