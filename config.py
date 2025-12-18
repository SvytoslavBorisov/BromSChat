# config.py
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class Config:
    telegram_bot_token: str
    chat_model: str
    extractor_model: str
    embed_model: str
    temperature: float
    debug_extractor: bool
    debug_prompts: bool
    debug_memory: bool
    data_dir: Path
    state_dir: Path
    log_file: Path
    max_turns_in_prompt: int
    top_k_memories: int
    game_emojis: list[str]
    dedupe_threshold: float
    semantic_duplicate_threshold: float
    memory_half_life_days: float
    profile_extract_max_chars: int


def _get_env(name: str) -> str:
    v = os.getenv(name, "").strip()
    if not v:
        raise RuntimeError(f"Переменная окружения {name} не задана")
    return v


def load_config() -> Config:
    load_dotenv()

    token = _get_env("TELEGRAM_BOT_TOKEN")
    chat_model = _get_env("OLLAMA_CHAT_MODEL")
    extractor_model = _get_env("OLLAMA_EXTRACTOR_MODEL")
    embed_model = _get_env("OLLAMA_EMBED_MODEL")

    temp_raw = os.getenv("MODEL_TEMPERATURE", "0.4").strip()
    try:
        temperature = float(temp_raw)
    except ValueError as e:
        raise RuntimeError("MODEL_TEMPERATURE должен быть числом") from e

    debug_raw = os.getenv("DEBUG_EXTRACTOR", "0").strip().lower()
    debug_extractor = debug_raw in ("1", "true", "yes", "y", "on")

    dbg_prompts_raw = os.getenv("DEBUG_PROMPTS", "0").strip().lower()
    debug_prompts = dbg_prompts_raw in ("1", "true", "yes", "y", "on")

    dbg_mem_raw = os.getenv("DEBUG_MEMORY", "0").strip().lower()
    debug_memory = dbg_mem_raw in ("1", "true", "yes", "y", "on")

    data_dir = Path(__file__).with_name("data")
    state_dir = data_dir / "state"
    log_file = data_dir / "requests.log"

    def _get_int(name: str, default: int) -> int:
        raw = os.getenv(name, str(default)).strip()
        try:
            return int(raw)
        except ValueError as e:
            raise RuntimeError(f"{name} должен быть целым числом") from e

    def _get_float(name: str, default: float) -> float:
        raw = os.getenv(name, str(default)).strip()
        try:
            return float(raw)
        except ValueError as e:
            raise RuntimeError(f"{name} должен быть числом") from e

    max_turns_in_prompt = _get_int("MAX_TURNS_IN_PROMPT", 20)
    top_k_memories = _get_int("TOP_K_MEMORIES", 100)
    dedupe_threshold = _get_float("DEDUPE_THRESHOLD", 0.9)
    semantic_duplicate_threshold = _get_float("SEMANTIC_DUP_THRESHOLD", 0.85)
    memory_half_life_days = _get_float("MEMORY_HALF_LIFE_DAYS", 14.0)
    profile_extract_max_chars = _get_int("PROFILE_EXTRACT_MAX_CHARS", 4000)
    game_emojis = ["🎲", "🏀", "⚽", "🎯", "🎳", "🎰"]

    return Config(
        telegram_bot_token=token,
        chat_model=chat_model,
        extractor_model=extractor_model,
        embed_model=embed_model,
        temperature=temperature,
        debug_extractor=debug_extractor,
        debug_prompts=debug_prompts,
        debug_memory=debug_memory,
        data_dir=data_dir,
        state_dir=state_dir,
        log_file=log_file,
        max_turns_in_prompt=max_turns_in_prompt,
        top_k_memories=top_k_memories,
        game_emojis=game_emojis,
        dedupe_threshold=dedupe_threshold,
        semantic_duplicate_threshold=semantic_duplicate_threshold,
        memory_half_life_days=memory_half_life_days,
        profile_extract_max_chars=profile_extract_max_chars,
    )
