import time

import pytest
from langchain_core.embeddings import Embeddings

from memory_store import JsonStateStore, MemoryNote


class FakeEmbeddings(Embeddings):
    def __init__(self, mapping):
        self.mapping = mapping

    def embed_documents(self, texts):
        return [self.embed_query(t) for t in texts]

    def embed_query(self, text):
        return self.mapping.get(text, [0.0, 0.0])


@pytest.fixture()
def store(tmp_path):
    return JsonStateStore(tmp_path / "state")


def test_add_and_retrieve(store):
    now = int(time.time())
    store.add_memories(
        user_id=1,
        new_notes=[
            MemoryNote(text="факт про чай", embedding=[1.0, 0.0], saved_at=now, ttl_days=365, importance=0.5),
            MemoryNote(text="факт про спорт", embedding=[0.0, 1.0], saved_at=now, ttl_days=365, importance=0.5),
        ],
    )

    st = store.load_user(1)
    assert len(st.memories) == 2

    emb = FakeEmbeddings({"чай": [1.0, 0.0], "спорт": [0.0, 1.0]})
    retriever = store.build_retriever(st, emb, top_k=1)
    assert retriever is not None

    docs = retriever.get_relevant_documents("чай")
    assert docs
    assert docs[0].page_content == "факт про чай"
    assert "importance" in docs[0].metadata


def test_ttl_expiration(store):
    now = int(time.time())
    expired_saved_at = now - 3 * 86400
    payload = {
        "history": [],
        "memories": [
            {
                "text": "старый факт",
                "embedding": [1.0, 0.0],
                "saved_at": expired_saved_at,
                "ttl_days": 1,
                "importance": 0.5,
            }
        ],
        "game": {},
    }

    store._write_user_unlocked(1, payload)

    st = store.load_user(1)
    assert st.memories == []
