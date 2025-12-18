# memory_store.py
from __future__ import annotations

import json
import time
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List
import threading

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.embeddings import Embeddings
from langchain_community.vectorstores import FAISS


@dataclass
class MemoryNote:
    text: str
    embedding: List[float]
    saved_at: int
    ttl_days: int
    importance: float
    updated_at: int | None = None


@dataclass
class GameSession:
    active: bool = False
    emoji: str | None = None
    last_bot_roll: int | None = None
    last_user_roll: int | None = None
    rounds_played: int = 0
    user_wins: int = 0
    bot_wins: int = 0
    draws: int = 0
    streak_user: int = 0
    streak_bot: int = 0
    phase: str = "idle"  # idle | waiting_user | resolving


@dataclass
class UserState:
    history: List[BaseMessage]
    memories: List[MemoryNote]
    game: GameSession
    profile: List[str] | None = None


def _msg_to_dict(m: BaseMessage) -> Dict[str, Any]:
    if isinstance(m, HumanMessage):
        role = "human"
    elif isinstance(m, AIMessage):
        role = "ai"
    elif isinstance(m, SystemMessage):
        role = "system"
    else:
        role = "human"
    return {"role": role, "content": m.content}


def _dict_to_msg(d: Dict[str, str]) -> BaseMessage:
    role = d.get("role", "human")
    content = d.get("content", "")
    if role == "ai":
        return AIMessage(content=content)
    if role == "system":
        return SystemMessage(content=content)
    return HumanMessage(content=content)



_TOPIC_PATTERNS: Dict[str, List[re.Pattern[str]]] = {
    "name": [re.compile(r"пользов[ао]теля\s+зовут\s+.+", re.IGNORECASE)],
    "city": [re.compile(r"пользователь\s+(?:жив[её]т|из)\s+.+", re.IGNORECASE)],
    "occupation": [re.compile(r"пользователь\s+(?:работает|учится|является)\s+.+", re.IGNORECASE)],
}


def _detect_conflict_topic(text: str) -> str | None:
    for topic, patterns in _TOPIC_PATTERNS.items():
        if any(pattern.search(text) for pattern in patterns):
            return topic
    return None


def _normalize_text_key(text: str) -> str:
    norm = unicodedata.normalize("NFKD", text or "").lower()
    norm = re.sub(r"[^a-zа-яё0-9]+", " ", norm)
    return norm.strip()


def _cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
    dot = sum(x * y for x, y in zip(vec_a, vec_b))
    if dot <= 0.0:
        return 0.0
    na = sum(x * x for x in vec_a)
    nb = sum(y * y for y in vec_b)
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return dot / ((na * nb) ** 0.5)


def score_memory(similarity: float, importance: float, age_seconds: float, half_life_days: float = 14.0) -> float:

    if similarity <= 0.0:
        return 0.0
    decay = pow(2.718281828, -age_seconds / (half_life_days * 86400.0)) if half_life_days > 0 else 1.0
    return similarity * (1.0 + 0.5 * max(0.0, min(importance, 1.0))) * decay


def _is_semantic_duplicate(note: MemoryNote, existing: List[MemoryNote], threshold: float = 0.85) -> bool:
    if not note.embedding:
        return False
    for other in existing:
        if not other.embedding:
            continue
        # fast cosine approximation via normalized dot product
        dot = sum(x * y for x, y in zip(note.embedding, other.embedding))
        if dot <= 0.0:
            continue
        na = sum(x * x for x in note.embedding)
        nb = sum(y * y for y in other.embedding)
        if na <= 0.0 or nb <= 0.0:
            continue
        if dot / ((na * nb) ** 0.5) >= threshold:
            return True
    return False


def dedupe_memory(
    new_text: str,
    existing_memories: List[MemoryNote],
    *,
    new_embedding: List[float] | None = None,
    threshold: float = 0.9,
) -> MemoryNote | None:
    """Find a close match by semantic or normalized text; return existing memory to reuse."""

    key = _normalize_text_key(new_text)
    best: MemoryNote | None = None
    best_score = 0.0

    for mem in existing_memories:
        if key and _normalize_text_key(mem.text) == key:
            return mem

        if not new_embedding or not mem.embedding:
            continue

        score = _cosine_similarity(new_embedding, mem.embedding)
        if score > best_score:
            best_score = score
            best = mem

    if best and best_score >= threshold:
        return best

    return None


class JsonStateStore:
    def __init__(
        self,
        path: Path,
        *,
        dedupe_threshold: float = 0.9,
        semantic_duplicate_threshold: float = 0.85,
        half_life_days: float = 14.0,
    ) -> None:
        self.path = path
        self.path.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._dedupe_threshold = dedupe_threshold
        self._semantic_duplicate_threshold = semantic_duplicate_threshold
        self._half_life_days = half_life_days
        self._migrate_legacy_if_needed()

    def _legacy_file(self) -> Path:
        return self.path.parent / f"{self.path.name}.json"

    def _migrate_legacy_if_needed(self) -> None:
        legacy = self._legacy_file()
        if not legacy.exists() or any(self.path.iterdir()):
            return
        try:
            raw = legacy.read_text(encoding="utf-8")
            data = json.loads(raw)
            users = data.get("users", {}) if isinstance(data, dict) else {}
        except Exception:
            return

        if not isinstance(users, dict):
            return

        for user_id, payload in users.items():
            self._write_user_unlocked(str(user_id), payload if isinstance(payload, dict) else {})

        backup = legacy.with_name(legacy.name + ".bak")
        try:
            legacy.rename(backup)
        except Exception:
            pass

    def _user_path(self, user_id: int | str) -> Path:
        return self.path / f"{user_id}.json"

    def _read_user_unlocked(self, user_id: int | str) -> Dict[str, Any]:
        user_file = self._user_path(user_id)
        if not user_file.exists():
            return {}
        try:
            raw = user_file.read_text(encoding="utf-8")
            data = json.loads(raw)
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _write_user_unlocked(self, user_id: int | str, data: Dict[str, Any]) -> None:
        user_file = self._user_path(user_id)
        tmp_file = user_file.with_suffix(".tmp")
        tmp_file.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp_file.replace(user_file)

    def _deserialize_user(self, raw_user: Any) -> UserState:
        if not isinstance(raw_user, dict):
            return UserState(history=[], memories=[], game=GameSession())

        hist_raw = raw_user.get("history", []) or []
        history: List[BaseMessage] = []
        for item in hist_raw:
            if isinstance(item, dict):
                try:
                    history.append(_dict_to_msg(item))
                except Exception:
                    pass

        now = int(time.time())
        mem_raw = raw_user.get("memories", []) or []
        memories: List[MemoryNote] = []
        for item in mem_raw:
            if not isinstance(item, dict):
                continue
            text = str(item.get("text", "")).strip()
            emb = item.get("embedding", [])
            saved_at = int(item.get("saved_at", now))
            ttl_days = int(item.get("ttl_days", 365))
            importance = float(item.get("importance", 0.5))
            updated_at = int(item.get("updated_at", saved_at))

            if not text or not isinstance(emb, list) or not emb:
                continue
            if ttl_days > 0 and now - saved_at > ttl_days * 86400:
                continue

            try:
                emb_f = [float(x) for x in emb]
            except Exception:
                continue

            memories.append(
                MemoryNote(
                    text=text,
                    embedding=emb_f,
                    saved_at=saved_at,
                    ttl_days=ttl_days,
                    importance=importance,
                    updated_at=updated_at,
                )
            )

        game_raw = raw_user.get("game", {}) or {}
        emoji_raw = game_raw.get("emoji")
        last_bot_raw = game_raw.get("last_bot_roll")
        last_user_raw = game_raw.get("last_user_roll")

        game = GameSession(
            active=bool(game_raw.get("active", False)),
            emoji=str(emoji_raw) if emoji_raw else None,
            last_bot_roll=int(last_bot_raw) if last_bot_raw is not None else None,
            last_user_roll=int(last_user_raw) if last_user_raw is not None else None,
            rounds_played=int(game_raw.get("rounds_played", 0) or 0),
            user_wins=int(game_raw.get("user_wins", 0) or 0),
            bot_wins=int(game_raw.get("bot_wins", 0) or 0),
            draws=int(game_raw.get("draws", 0) or 0),
            streak_user=int(game_raw.get("streak_user", 0) or 0),
            streak_bot=int(game_raw.get("streak_bot", 0) or 0),
            phase=str(game_raw.get("phase", "idle") or "idle"),
        )

        profile = raw_user.get("profile") or []
        if not isinstance(profile, list):
            profile = []
        profile = [str(p) for p in profile if p]

        return UserState(history=history, memories=memories, game=game, profile=profile)

    def _serialize_user(
        self,
        history: List[BaseMessage],
        memories: List[MemoryNote],
        game: GameSession,
        profile: List[str] | None = None,
    ) -> Dict[str, Any]:
        return {
            "history": [_msg_to_dict(m) for m in history],
            "memories": [
                {
                    "text": mn.text,
                    "embedding": mn.embedding,
                    "saved_at": mn.saved_at,
                    "ttl_days": mn.ttl_days,
                    "importance": mn.importance,
                    "updated_at": mn.updated_at or mn.saved_at,
                }
                for mn in memories
            ],
            "game": {
                "active": bool(game.active),
                "emoji": game.emoji,
                "last_bot_roll": game.last_bot_roll,
                "last_user_roll": game.last_user_roll,
                "rounds_played": game.rounds_played,
                "user_wins": game.user_wins,
                "bot_wins": game.bot_wins,
                "draws": game.draws,
                "streak_user": game.streak_user,
                "streak_bot": game.streak_bot,
                "phase": game.phase,
            },
            "profile": profile or [],
        }

    def load_user(self, user_id: int) -> UserState:
        with self._lock:
            data = self._read_user_unlocked(user_id)
            return self._deserialize_user(data)

    def save_user(
        self,
        user_id: int,
        history: List[BaseMessage],
        memories: List[MemoryNote],
        game: GameSession | None = None,
        profile: List[str] | None = None,
    ) -> None:
        with self._lock:
            payload = self._serialize_user(history, memories, game or GameSession(), profile)
            self._write_user_unlocked(user_id, payload)

    def add_memories(
        self,
        user_id: int,
        new_notes: List[MemoryNote],
        reporter: Callable[[MemoryNote, str, Dict[str, Any]], None] | None = None,
    ) -> None:
        with self._lock:
            st = self._deserialize_user(self._read_user_unlocked(user_id))

            existing_keys = {_normalize_text_key(m.text) for m in st.memories if m.text}
            now = int(time.time())

            for n in new_notes:
                topic = _detect_conflict_topic(n.text)
                if topic:
                    st.memories = [m for m in st.memories if _detect_conflict_topic(m.text) != topic]
                    existing_keys = {_normalize_text_key(m.text) for m in st.memories if m.text}
                    if reporter:
                        reporter(n, "topic_conflict_reset", {"topic": topic})

                duplicate = dedupe_memory(
                    n.text,
                    st.memories,
                    new_embedding=n.embedding,
                    threshold=self._dedupe_threshold,
                )
                if duplicate:
                    duplicate.importance = max(duplicate.importance, n.importance)
                    duplicate.embedding = n.embedding or duplicate.embedding
                    duplicate.updated_at = now
                    if reporter:
                        reporter(
                            n,
                            "merged_existing",
                            {
                                "importance": duplicate.importance,
                                "updated_at": duplicate.updated_at,
                                "ttl_days": duplicate.ttl_days,
                            },
                        )
                    continue

                key = _normalize_text_key(n.text)
                if key and key in existing_keys:
                    if reporter:
                        reporter(n, "skipped_text_duplicate", {"importance": n.importance, "ttl_days": n.ttl_days})
                    continue
                if _is_semantic_duplicate(n, st.memories, threshold=self._semantic_duplicate_threshold):
                    if reporter:
                        reporter(n, "skipped_semantic_duplicate", {"importance": n.importance, "ttl_days": n.ttl_days})
                    continue
                n.updated_at = n.updated_at or now
                st.memories.append(n)
                if reporter:
                    reporter(n, "saved", {"importance": n.importance, "ttl_days": n.ttl_days})
                if key:
                    existing_keys.add(key)

            if len(st.memories) > 200:
                st.memories = st.memories[-200:]

            payload = self._serialize_user(st.history, st.memories, st.game, st.profile)
            self._write_user_unlocked(user_id, payload)

    def iter_user_files(self) -> List[Path]:
        with self._lock:
            return sorted(self.path.glob("*.json"))

    def build_retriever(self, st: UserState, embedding_model: Embeddings, top_k: int = 8, now_ts: int | None = None):
        now_ts = now_ts or int(time.time())

        texts: List[str] = []
        vectors: List[List[float]] = []
        metadatas: List[Dict[str, Any]] = []

        for m in st.memories:
            if not m.text or not m.embedding:
                continue
            texts.append(m.text)
            vectors.append(m.embedding)
            metadatas.append(
                {
                    "importance": float(m.importance),
                    "ttl_days": int(m.ttl_days),
                    "saved_at": int(m.saved_at),
                    "updated_at": int(m.updated_at or m.saved_at),
                }
            )

        if not texts:
            return None

        store = FAISS.from_embeddings(
            text_embeddings=list(zip(texts, vectors)),
            embedding=embedding_model,
            metadatas=metadatas,
        )

        retriever = store

        def _get_docs(query: str):
            raw = retriever.similarity_search_with_score(query, k=len(texts))
            rescored = []
            for doc, sim in raw:
                meta = doc.metadata or {}
                age = max(0, now_ts - int(meta.get("updated_at", meta.get("saved_at", now_ts))))
                score = score_memory(
                    sim,
                    float(meta.get("importance", 0.5)),
                    age,
                    half_life_days=self._half_life_days,
                )
                rescored.append((doc, score))
            rescored.sort(key=lambda t: t[1], reverse=True)
            return [d for d, _ in rescored[:top_k]]

        class _Retriever:
            def get_relevant_documents(self, query: str):
                return _get_docs(query)

        return _Retriever()
