# bot.py
from __future__ import annotations

import asyncio
import json
import logging
import random
import re
import time
import zipfile
from functools import wraps
from typing import List, Dict

from aiogram import Bot, Dispatcher, F
from aiogram.exceptions import TelegramBadRequest
from aiogram.filters import Command
from aiogram.types import CallbackQuery, FSInputFile, InlineKeyboardButton, InlineKeyboardMarkup, Message

from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from application_context import ApplicationContext
from chains.chat_chain import build_query_rewriter, take_last_messages
from chains.memory_chain import build_extractor_chain, build_repair_chain, build_validator_chain
from chains.memory_summarizer import build_memory_summarizer
from chains.router_chain import (
    build_game_emoji_chain,
    build_game_intent_chain,
    build_game_reply_chain,
    build_game_tool_chain,
    parse_intent,
)
from config import load_config
from memory_pipeline import run_memory_pipeline
from chat_service import generate_chat_reply
from doc_ingest_service import DocIngestService
from memory_store import JsonStateStore, MemoryNote, score_memory
from memory_extractor import _filter_notes
from prompts import SYSTEM_PROMPT, format_relevant_memories, format_user_profile


def pick_game_emoji(emojis: List[str], current: str | None = None) -> str:
    if current:
        return current
    return random.choice(emojis)


def next_game_emoji(emojis: List[str], current: str | None) -> str:
    if not emojis:
        return current or "🎲"
    if current not in emojis:
        return emojis[0]
    idx = emojis.index(current)
    return emojis[(idx + 1) % len(emojis)]


def update_game_score(game, outcome: str) -> None:
    if outcome not in {"user_win", "bot_win", "draw"}:
        return
    game.rounds_played += 1
    if outcome == "user_win":
        game.user_wins += 1
        game.streak_user += 1
        game.streak_bot = 0
    elif outcome == "bot_win":
        game.bot_wins += 1
        game.streak_bot += 1
        game.streak_user = 0
    else:
        game.draws += 1
        game.streak_user = 0
        game.streak_bot = 0
    game.phase = "waiting_user"


def game_keyboard(current_emoji: str) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [InlineKeyboardButton(text="🎲 Бросить", callback_data="game_throw")],
            [InlineKeyboardButton(text="🔁 Сменить режим", callback_data="game_change")],
            [InlineKeyboardButton(text="⛔ Стоп", callback_data="game_stop")],
        ]
    )


def main_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(text="Профиль", callback_data="action_profile"),
                InlineKeyboardButton(text="Экспорт памяти", callback_data="action_export"),
            ],
            [
                InlineKeyboardButton(text="Очистить память", callback_data="action_reset"),
                InlineKeyboardButton(text="Помощь", callback_data="action_help"),
            ],
            [InlineKeyboardButton(text="Демо", callback_data="action_demo")],
        ]
    )


def log_request(ctx: ApplicationContext, stage: str, payload) -> None:
    try:
        record = {"ts": int(time.time()), "stage": stage, "payload": payload}
        line = json.dumps(record, ensure_ascii=False, default=str)
        ctx.logger.info(line)
    except Exception:
        ctx.logger.debug("Failed to log request for stage=%s", stage)


def to_thread(func, *args, **kwargs):
    return asyncio.to_thread(func, *args, **kwargs)


PROFILE_INTERVAL = 6

_user_locks: Dict[int, asyncio.Lock] = {}


def get_user_lock(user_id: int) -> asyncio.Lock:
    lock = _user_locks.get(user_id)
    if lock is None:
        lock = asyncio.Lock()
        _user_locks[user_id] = lock
    return lock


def escape_md(text: str) -> str:
    """Escape MarkdownV2 special chars."""
    if not text:
        return ""
    specials = r"_[]()~`>#+-=|{}.!"  # '*' omitted to allow bold markers we set explicitly
    escaped = text.replace("\\", "\\\\")
    for ch in specials:
        escaped = escaped.replace(ch, f"\\{ch}")
    return escaped


async def extract_profile_from_history(chat_history, extractor_chain, extractor_parser, repair_chain, max_chars: int = 4000):
    text_parts = [getattr(m, "content", "") for m in chat_history if getattr(m, "content", "")]
    full_text = "\n".join(text_parts).strip()
    if max_chars > 0 and len(full_text) > max_chars:
        full_text = full_text[-max_chars:]
    if not full_text:
        return []

    raw = ""
    try:
        raw = await to_thread(extractor_chain.invoke, {"user_text": full_text})
        parsed = extractor_parser.parse(raw)
    except Exception:
        if repair_chain is None:
            return []
        try:
            fixed = await to_thread(repair_chain.invoke, {"text": raw or full_text})
            parsed = extractor_parser.parse(fixed)
        except Exception:
            return []

    notes = _filter_notes(parsed.notes)
    return [n.text for n in notes]


def merge_profile(existing: List[str] | None, new_items: List[str]) -> List[str]:
    def _key(text: str) -> str:
        base = text.strip().lower()
        base = re.sub(r"[^a-zа-яё0-9]+", " ", base)
        return " ".join(base.split())

    seen = set()
    merged: List[str] = []
    for item in (existing or []) + new_items:
        if not item:
            continue
        key = _key(item)
        if not key or key in seen:
            continue
        seen.add(key)
        merged.append(item.strip())
    return merged


def with_typing(action: str = "typing"):
    def decorator(func):
        @wraps(func)
        async def wrapper(message: Message, *args, **kwargs):
            bot = getattr(message, "bot", None)
            chat = getattr(message, "chat", None)
            if bot and chat and getattr(chat, "id", None) is not None:
                try:
                    await bot.send_chat_action(chat_id=chat.id, action=action)
                except Exception:
                    pass
            return await func(message, *args, **kwargs)

        return wrapper

    return decorator


async def embed_query(ctx: ApplicationContext, text: str) -> List[float]:
    return await to_thread(ctx.vectorstore.embed_query, text)


async def cmd_start(message: Message) -> None:
    await message.answer(
        "Привет! Я бот с долговременной памятью.\n"
        "Команды:\n"
        "/profile — показать память\n"
        "/reset — сбросить историю диалога\n"
        "/export — выгрузить архив памяти\n"
        "/doc_add — добавить документ (файл)\n"
        "/doc_qa <вопрос> — спросить по документам\n",
        reply_markup=main_keyboard(),
    )


async def cmd_profile(message: Message, ctx: ApplicationContext) -> None:
    if message.from_user is None:
        await message.answer("Не могу определить пользователя.")
        return
    st = ctx.memory_store.load_user(message.from_user.id)
    profile_text = st.profile or []
    memories_text = st.memories[-20:]
    reply_parts = []
    reply_parts.append("Профиль пользователя:" + ("\n" + "\n".join(f"- {p}" for p in profile_text) if profile_text else "\n— (пусто)"))
    reply_parts.append("\nПоследние воспоминания:" + ("\n" + "\n".join(f"- {m.text}" for m in memories_text) if memories_text else "\n— (нет)"))
    await message.answer("\n".join(reply_parts))


async def cmd_reset(message: Message, ctx: ApplicationContext) -> None:
    if message.from_user is None:
        await message.answer("Не могу определить пользователя.")
        return
    st = ctx.memory_store.load_user(message.from_user.id)
    st.history = []
    ctx.memory_store.save_user(message.from_user.id, st.history, st.memories, st.game, st.profile)
    await message.answer("История диалога сброшена. Память сохранена.")


async def cmd_export(message: Message, ctx: ApplicationContext) -> None:
    files = ctx.memory_store.iter_user_files()
    if not files:
        await message.answer("Память пока не создана.")
        return

    archive_path = ctx.config.data_dir / "state_export.zip"
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in files:
            zf.write(path, arcname=path.name)

    try:
        await message.answer_document(FSInputFile(str(archive_path)))
    finally:
        archive_path.unlink(missing_ok=True)


async def cmd_memory(message: Message, ctx: ApplicationContext) -> None:
    if message.from_user is None:
        await message.answer("Не могу определить пользователя.")
        return

    st = ctx.memory_store.load_user(message.from_user.id)
    history = st.history or []
    if not history:
        await message.answer("История пуста.")
        return

    debug_mode = bool(ctx.config.debug_prompts)
    slice_history = history if debug_mode else history[-10:]

    def _role_name(msg) -> str:
        if hasattr(msg, "type"):
            t = str(getattr(msg, "type", ""))
            if t:
                return t
        cls_name = msg.__class__.__name__.lower()
        if "human" in cls_name:
            return "user"
        if "ai" in cls_name:
            return "bot"
        if "system" in cls_name:
            return "system"
        return "other"

    lines = ["Диалоговая история:"]
    for m in slice_history:
        text = getattr(m, "content", "") or ""
        lines.append(f"- {_role_name(m)}: {text}")

    if not debug_mode and len(history) > len(slice_history):
        lines.append(f"… ещё {len(history) - len(slice_history)} сообщений скрыто. В debug режиме выводится всё.")

    await message.answer("\n".join(lines))


async def cmd_doc_add(message: Message, ctx: ApplicationContext, doc_service: DocIngestService, bot: Bot) -> None:
    if message.from_user is None:
        await message.answer("Не могу определить пользователя.")
        return
    if not message.document:
        await message.answer("Пришлите файл и добавьте подпись /doc_add или ответьте /doc_add на сообщение с файлом.")
        return

    upload_dir = ctx.config.data_dir / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)

    filename = message.document.file_name or "upload.bin"
    dest = upload_dir / filename
    try:
        await bot.download(message.document, destination=dest)
    except Exception as e:
        await message.answer(f"Не удалось скачать файл: {e}")
        return

    try:
        result = doc_service.ingest_file(message.from_user.id, dest)
    except ValueError as e:
        await message.answer(str(e))
        return
    except Exception as e:
        await message.answer(f"Не удалось обработать документ: {e}")
        return
    finally:
        try:
            dest.unlink(missing_ok=True)
        except Exception:
            pass

    await message.answer(f"Готово. Разбил на {result.get('chunks', 0)} фрагментов и добавил в поиск.")


@with_typing()
async def cmd_doc_qa(message: Message, ctx: ApplicationContext, doc_service: DocIngestService) -> None:
    if message.from_user is None:
        await message.answer("Не могу определить пользователя.")
        return
    text = (message.text or "").strip()
    parts = text.split(maxsplit=1)
    if len(parts) < 2:
        await message.answer("Формат: /doc_qa вопрос")
        return
    query = parts[1].strip()
    result = doc_service.answer(message.from_user.id, query, ctx.llm["chat"])
    if not result:
        await message.answer("Нет документов для ответа. Добавьте файл через /doc_add.")
        return

    sources = result.get("sources", [])
    answer = result.get("answer", "")
    if sources:
        src_text = "\n".join(f"• {s.get('source', '?')} ({s.get('chunk_id', '?')})" for s in sources)
        reply = f"{answer}\n\nИсточники:\n{src_text}"
    else:
        reply = answer
    await message.answer(reply)


async def cmd_game_help(message: Message) -> None:
    lines = [
        "*Игра в стикеры*",
        f"• {escape_md('Старт: скажи "давай играть" или пришли стикер-дайс.')}",
        f"• {escape_md('Стоп: напиши "стоп" — игра завершится.')}",
        f"• {escape_md('Эмодзи режимы: 🎲 / 🏀 / ⚽ / 🎯 / 🎳 / 🎰 (выбор по тексту: футбол, баскетбол, дартс, боулинг, слоты).')}",
        f"• {escape_md('Статус: /game_status')}",
    ]
    text = "\n".join(lines)
    await message.answer(text, parse_mode="MarkdownV2")


async def cmd_game_status(message: Message, ctx: ApplicationContext) -> None:
    if message.from_user is None:
        await message.answer("Не могу определить пользователя.")
        return

    st = ctx.memory_store.load_user(message.from_user.id)
    active = "Активна" if st.game.active else "Не активна"
    emoji = st.game.emoji or "—"
    bot_roll = st.game.last_bot_roll or 0
    user_roll = st.game.last_user_roll or 0
    score_line = f"Партии: {st.game.rounds_played}; Ты: {st.game.user_wins}; Бот: {st.game.bot_wins}; Ничьи: {st.game.draws}"
    streak_line = f"Серии — ты: {st.game.streak_user}, бот: {st.game.streak_bot}"

    lines = [
        "*Статус игры*",
        f"• Состояние: {escape_md(active)}",
        f"• Эмодзи: {escape_md(emoji)}",
        f"• Последний бросок бота: {bot_roll}",
        f"• Последний бросок пользователя: {user_roll}",
        f"• {escape_md(score_line)}",
        f"• {escape_md(streak_line)}",
    ]
    text = "\n".join(lines)
    await message.answer(text, parse_mode="MarkdownV2")


async def cold_start_handler(message: Message) -> str:
    text = (
        "Я пока ничего не нашёл в своей памяти по этой теме. Расскажите, что важно сохранить: как вас зовут, чем занимаетесь, что вам нравится?"
    )
    await message.answer(text)
    return text


@with_typing()
async def on_message(
    message: Message,
    query_rewrite_chain,
    extractor_chain,
    extractor_parser,
    repair_chain,
    validator_chain,
    game_tool_chain,
    game_intent_chain,
    game_intent_parser,
    game_intent_repair_chain,
    game_emoji_chain,
    game_reply_chain,
    ctx: ApplicationContext,
    doc_service: DocIngestService,
    summarizer_chain,
) -> None:
    if message.from_user is None:
        return

    user_id = message.from_user.id
    lock = get_user_lock(user_id)
    async with lock:
        await _on_message_locked(
            message,
            user_id,
            query_rewrite_chain,
            extractor_chain,
            extractor_parser,
            repair_chain,
            validator_chain,
            game_tool_chain,
            game_intent_chain,
            game_intent_parser,
            game_intent_repair_chain,
            game_emoji_chain,
            game_reply_chain,
            ctx,
            doc_service,
            summarizer_chain,
        )


async def _on_message_locked(
    message: Message,
    user_id: int,
    query_rewrite_chain,
    extractor_chain,
    extractor_parser,
    repair_chain,
    validator_chain,
    game_tool_chain,
    game_intent_chain,
    game_intent_parser,
    game_intent_repair_chain,
    game_emoji_chain,
    game_reply_chain,
    ctx: ApplicationContext,
    doc_service: DocIngestService,
    summarizer_chain,
) -> None:
    user_text = (message.text or "").strip()
    user_roll = message.dice.value if message.dice else None
    st = ctx.memory_store.load_user(user_id)
    st.profile = st.profile or []

    intent = ""
    try:
        await to_thread(log_request, ctx, "game_intent", {"text": user_text, "active": st.game.active})
        intent_raw = await to_thread(game_intent_chain.invoke, {"text": user_text, "active": st.game.active})
        intent_result = await to_thread(parse_intent, intent_raw, game_intent_parser, game_intent_repair_chain)
        intent = intent_result.intent if intent_result else ""
    except Exception:
        intent = ""

    intent = (intent or "").strip().lower()

    # Periodic profile refresh from chat history
    temp_history = list(st.history) + [HumanMessage(content=user_text)]
    if len(temp_history) % PROFILE_INTERVAL == 0:
        new_profile = await extract_profile_from_history(
            temp_history,
            extractor_chain,
            extractor_parser,
            repair_chain,
            max_chars=ctx.config.profile_extract_max_chars,
        )
        if new_profile:
            st.profile = merge_profile(st.profile, new_profile)
            ctx.memory_store.save_user(user_id, st.history, st.memories, st.game, st.profile)

    chosen_emoji = st.game.emoji or ""
    try:
        await to_thread(log_request, ctx, "game_emoji", {"text": user_text, "current": chosen_emoji or "🎲"})
        chosen_emoji = await to_thread(
            game_emoji_chain.invoke,
            {"text": user_text, "current": chosen_emoji or "🎲"},
        )
    except Exception:
        chosen_emoji = st.game.emoji or ""
    chosen_emoji = (chosen_emoji or "").strip() or st.game.emoji or ""
    if chosen_emoji not in ctx.config.game_emojis:
        chosen_emoji = st.game.emoji or pick_game_emoji(ctx.config.game_emojis, None)

    tool_start = False
    start_reason = ""
    if not st.game.active:
        # Стартуем только при явном намерении или броске кубика, иначе игнорируем галлюцинации toolchain.
        explicit_start = intent == "start" or user_roll is not None
        if explicit_start:
            tool_start = True
            start_reason = "explicit-intent"
        else:
            try:
                await to_thread(log_request, ctx, "game_tool", {"text": user_text, "active": st.game.active})
                tool_result = await to_thread(game_tool_chain.invoke, {"text": user_text, "active": st.game.active})
                if isinstance(tool_result, AIMessage):
                    for call in tool_result.tool_calls or []:
                        if call.get("name") == "start_dice_game":
                            tool_start = True
                            args = call.get("args") or {}
                            start_reason = str(args.get("reason", ""))
                            break
            except Exception:
                tool_start = False

        # Защита: не стартуем без намерения, даже если модель вызвала инструмент.
        if tool_start and not explicit_start:
            tool_start = False

    if st.game.active:
        if intent == "stop":
            st.game.active = False
            st.game.phase = "idle"
            ctx.memory_store.save_user(user_id, st.history, st.memories, st.game, st.profile)
            try:
                await to_thread(
                    log_request,
                    ctx,
                    "game_reply_stop",
                    {
                        "phase": "stop",
                        "user_text": user_text,
                        "emoji": pick_game_emoji(ctx.config.game_emojis, st.game.emoji),
                        "bot_roll": st.game.last_bot_roll or 0,
                        "user_roll": st.game.last_user_roll or 0,
                        "outcome": "unknown",
                    },
                )
                stop_reply = await to_thread(
                    game_reply_chain.invoke,
                    {
                        "phase": "stop",
                        "user_text": user_text,
                        "emoji": pick_game_emoji(ctx.config.game_emojis, st.game.emoji),
                        "bot_roll": st.game.last_bot_roll or 0,
                        "user_roll": st.game.last_user_roll or 0,
                        "outcome": "unknown",
                    },
                )
            except Exception:
                stop_reply = "Ладно, прекращаем игру."
            await message.answer(stop_reply, reply_markup=game_keyboard(st.game.emoji or pick_game_emoji(ctx.config.game_emojis, None)))
            return

        if user_roll is not None:
            st.game.phase = "resolving"
            st.game.last_user_roll = user_roll
        elif st.game.phase == "waiting_user":
            await message.answer("Кинь кубик 🎲", reply_markup=game_keyboard(st.game.emoji or pick_game_emoji(ctx.config.game_emojis, None)))
            return

        outcome = "unknown"
        if st.game.last_bot_roll is not None and st.game.last_user_roll is not None:
            if st.game.last_user_roll > st.game.last_bot_roll:
                outcome = "user_win"
            elif st.game.last_user_roll < st.game.last_bot_roll:
                outcome = "bot_win"
            else:
                outcome = "draw"

        st.game.emoji = chosen_emoji or pick_game_emoji(ctx.config.game_emojis, st.game.emoji)
        if outcome in {"user_win", "bot_win", "draw"}:
            update_game_score(st.game, outcome)
        ctx.memory_store.save_user(user_id, st.history, st.memories, st.game, st.profile)
        try:
            await to_thread(
                log_request,
                ctx,
                "game_reply_turn",
                {
                    "phase": "turn",
                    "user_text": user_text or "(бросок)",
                    "emoji": st.game.emoji,
                    "bot_roll": st.game.last_bot_roll or 0,
                    "user_roll": st.game.last_user_roll or 0,
                    "outcome": outcome,
                },
            )
            reply = await to_thread(
                game_reply_chain.invoke,
                {
                    "phase": "turn",
                    "user_text": user_text or "(бросок)",
                    "emoji": st.game.emoji,
                    "bot_roll": st.game.last_bot_roll or 0,
                    "user_roll": st.game.last_user_roll or 0,
                    "outcome": outcome,
                },
            )
        except Exception:
            reply = "Ловлю твоё настроение и кидаю дальше!"
        await message.answer(reply, reply_markup=game_keyboard(st.game.emoji))
        dice_msg = await message.answer_dice(emoji=st.game.emoji)
        st.game.last_bot_roll = dice_msg.dice.value if dice_msg and dice_msg.dice else None
        st.game.last_user_roll = None
        st.game.phase = "waiting_user"
        ctx.memory_store.save_user(user_id, st.history, st.memories, st.game, st.profile)
        if st.game.rounds_played >= 3 and st.game.rounds_played % 3 == 0:
            score_text = (
                "Счёт: {u}–{b} (ничьи: {d}), серии: ты {su}, бот {sb}".format(
                    u=st.game.user_wins,
                    b=st.game.bot_wins,
                    d=st.game.draws,
                    su=st.game.streak_user,
                    sb=st.game.streak_bot,
                )
            )
            await message.answer(score_text, reply_markup=game_keyboard(st.game.emoji))
        return

    if tool_start:
        st.game.active = True
        st.game.emoji = chosen_emoji or pick_game_emoji(ctx.config.game_emojis, st.game.emoji)
        st.game.last_bot_roll = None
        st.game.last_user_roll = None
        st.game.phase = "waiting_user"
        st.game.rounds_played = 0
        st.game.user_wins = 0
        st.game.bot_wins = 0
        st.game.draws = 0
        st.game.streak_user = 0
        st.game.streak_bot = 0
        ctx.memory_store.save_user(user_id, st.history, st.memories, st.game, st.profile)
        try:
            await to_thread(
                log_request,
                ctx,
                "game_reply_start",
                {
                    "phase": "start",
                    "user_text": user_text or "(старт)",
                    "emoji": st.game.emoji,
                    "bot_roll": 0,
                    "user_roll": 0,
                    "outcome": "unknown",
                    "reason": start_reason,
                },
            )
            start_reply = await to_thread(
                game_reply_chain.invoke,
                {
                    "phase": "start",
                    "user_text": user_text or "(старт)",
                    "emoji": st.game.emoji,
                    "bot_roll": 0,
                    "user_roll": 0,
                    "outcome": "unknown",
                },
            )
        except Exception:
            start_reply = "Давай сыграем! Бросаю первым."
        await message.answer(start_reply, reply_markup=game_keyboard(st.game.emoji))
        dice_msg = await message.answer_dice(emoji=st.game.emoji)
        st.game.last_bot_roll = dice_msg.dice.value if dice_msg and dice_msg.dice else None
        st.game.last_user_roll = None
        st.game.phase = "waiting_user"
        ctx.memory_store.save_user(user_id, st.history, st.memories, st.game, st.profile)
        return

    try:
        await to_thread(log_request, ctx, "query_rewrite", {"input": user_text})
        retrieval_query = await to_thread(query_rewrite_chain.invoke, {"input": user_text})
    except Exception:
        retrieval_query = user_text

    pipeline_result = None
    try:
        pipeline_result = await run_memory_pipeline(
            ctx,
            user_id=user_id,
            user_text=user_text,
            extractor_chain=extractor_chain,
            extractor_parser=extractor_parser,
            repair_chain=repair_chain,
            validator_chain=validator_chain,
            embed_func=lambda t: embed_query(ctx, t),
        )
    except Exception as e:
        logging.warning("Memory pipeline failed: %s", e)

    # Memory summarization when too many memories
    st = ctx.memory_store.load_user(user_id)
    if len(st.memories) > ctx.config.top_k_memories:
        try:
            facts = "\n".join(m.text for m in st.memories[-200:])
            summary = await to_thread(summarizer_chain.invoke, {"facts": facts})
            vec = await embed_query(ctx, summary)
            summary_note = MemoryNote(
                text=f"Сводка воспоминаний: {summary}",
                embedding=vec,
                saved_at=int(time.time()),
                ttl_days=365,
                importance=0.8,
                updated_at=int(time.time()),
            )
            ctx.memory_store.add_memories(user_id, [summary_note])

            # Прореживаем память по убыванию score (важность+свежесть), чтобы не терять значимые факты
            st = ctx.memory_store.load_user(user_id)
            now_ts = int(time.time())
            scored = []
            for m in st.memories:
                age = max(0, now_ts - int(m.updated_at or m.saved_at))
                sc = score_memory(1.0, m.importance, age, half_life_days=ctx.config.memory_half_life_days)
                scored.append((sc, m))
            scored.sort(key=lambda t: t[0], reverse=True)
            st.memories = [m for _, m in scored[: ctx.config.top_k_memories]]
            ctx.memory_store.save_user(user_id, st.history, st.memories, st.game, st.profile)
        except Exception as e:
            logging.warning("Memory summarization failed: %s", e)

    if pipeline_result and ctx.config.debug_memory and pipeline_result.debug_message:
        await message.answer(pipeline_result.debug_message)

    st = ctx.memory_store.load_user(user_id)
    retriever = ctx.memory_store.build_retriever(st, ctx.vectorstore, top_k=ctx.config.top_k_memories)

    docs = []
    if retriever:
        try:
            docs = await to_thread(retriever.get_relevant_documents, retrieval_query)
        except Exception:
            docs = []

    if not docs:
        cold_start_reply = await cold_start_handler(message)
        st.history.append(HumanMessage(content=user_text))
        st.history.append(AIMessage(content=cold_start_reply))
        ctx.memory_store.save_user(user_id, st.history, st.memories, st.game, st.profile)
        return

    try:
        answer, new_history = await generate_chat_reply(
            ctx,
            st=st,
            user_text=user_text,
            retrieval_query=retrieval_query,
            retriever=retriever,
            docs=docs,
            query_rewrite_chain=query_rewrite_chain,
        )
    except Exception as e:
        await message.answer(f"Ошибка генерации ответа: {e}")
        return

    fresh = ctx.memory_store.load_user(user_id)
    fresh.history = list(new_history)
    ctx.memory_store.save_user(user_id, fresh.history, fresh.memories, fresh.game, fresh.profile)

    await message.answer(answer)

    if ctx.config.debug_prompts:
        memories_texts = [d.page_content for d in docs][:5]
        relevant_block = format_relevant_memories(memories_texts)
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", SYSTEM_PROMPT),
                MessagesPlaceholder("chat_history"),
                ("human", "{input}"),
            ]
        )
        formatted = prompt.format_prompt(
            input=user_text,
            chat_history=take_last_messages(fresh.history, ctx.config.max_turns_in_prompt),
            relevant_memories=relevant_block,
            user_profile=format_user_profile(fresh.profile or []),
        ).to_string()
        prompt_len = len(formatted)

        summary = (
            "DEBUG: intent={intent}; memories={mems}; prompt_chars={plen}".format(
                intent=intent or "", mems=" | ".join(memories_texts) or "-", plen=prompt_len
            )
        )
        await message.answer(summary)


def create_app():
    cfg = load_config()

    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    cfg.state_dir.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("fitness_journal_bot")
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
        file_handler = logging.FileHandler(str(cfg.log_file), encoding="utf-8")
        file_handler.setFormatter(formatter)
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        logger.addHandler(stream_handler)

    llms = {
        "chat": ChatOllama(model=cfg.chat_model, temperature=cfg.temperature),
        "extractor": ChatOllama(model=cfg.extractor_model, temperature=0.0),
        "rewrite": ChatOllama(model=cfg.extractor_model, temperature=0.0),
        "game_intent": ChatOllama(model=cfg.extractor_model, temperature=0.0),
        "game_emoji": ChatOllama(model=cfg.extractor_model, temperature=0.0),
        "game_reply": ChatOllama(model=cfg.chat_model, temperature=max(0.3, cfg.temperature)),
    }

    emb = OllamaEmbeddings(model=cfg.embed_model)

    extractor_chain, extractor_parser = build_extractor_chain(llms["extractor"])
    repair_chain = build_repair_chain(llms["extractor"])
    validator_chain = build_validator_chain(llms["extractor"])
    summarizer_chain = build_memory_summarizer(llms["chat"])
    query_rewrite_chain = build_query_rewriter(llms["rewrite"])
    game_intent_chain, game_intent_parser, game_intent_repair_chain = build_game_intent_chain(llms["game_intent"])
    game_tool_chain = build_game_tool_chain(llms["game_intent"])
    game_emoji_chain = build_game_emoji_chain(llms["game_emoji"])
    game_reply_chain = build_game_reply_chain(llms["game_reply"])

    store = JsonStateStore(
        cfg.state_dir,
        dedupe_threshold=cfg.dedupe_threshold,
        semantic_duplicate_threshold=cfg.semantic_duplicate_threshold,
        half_life_days=cfg.memory_half_life_days,
    )
    doc_service = DocIngestService(cfg.data_dir / "doc_index", emb)

    ctx = ApplicationContext(
        llm=llms,
        memory_store=store,
        vectorstore=emb,
        config=cfg,
        logger=logger,
    )

    bot = Bot(token=cfg.telegram_bot_token)
    dp = Dispatcher()

    dp.message.register(cmd_start, Command("start"))

    async def _profile(m: Message):
        await cmd_profile(m, ctx)

    async def _reset(m: Message):
        await cmd_reset(m, ctx)

    async def _export(m: Message):
        await cmd_export(m, ctx)

    async def _memory(m: Message):
        await cmd_memory(m, ctx)

    async def _game_help(m: Message):
        await cmd_game_help(m)

    async def _game_status(m: Message):
        await cmd_game_status(m, ctx)

    async def _doc_add(m: Message):
        await cmd_doc_add(m, ctx, doc_service, bot)

    async def _doc_qa(m: Message):
        await cmd_doc_qa(m, ctx, doc_service)

    dp.message.register(_profile, Command("profile"))
    dp.message.register(_reset, Command("reset"))
    dp.message.register(_export, Command("export"))
    dp.message.register(_memory, Command("memory"))
    dp.message.register(_doc_add, Command("doc_add"))
    dp.message.register(_doc_qa, Command("doc_qa"))
    dp.message.register(_game_help, Command("game_help"))
    dp.message.register(_game_status, Command("game_status"))
    dp.message.register(_game_status, Command("score"))

    async def _callbacks(cb: CallbackQuery):
        try:
            await cb.answer()
        except TelegramBadRequest as exc:
            if "query is too old" in str(exc).lower() or "query id is invalid" in str(exc).lower():
                # Ignore stale callback presses to avoid crashing the bot.
                return
            raise
        data = cb.data or ""
        if data == "action_profile":
            if isinstance(cb.message, Message):
                await cmd_profile(cb.message, ctx)
        elif data == "action_export":
            if isinstance(cb.message, Message):
                await cmd_export(cb.message, ctx)
        elif data == "action_reset":
            if isinstance(cb.message, Message):
                await cmd_reset(cb.message, ctx)
        elif data == "action_help":
            if cb.message:
                await cb.message.answer(
                    "Команды:\n"
                    "/profile — показать память\n"
                    "/reset — сбросить историю диалога\n"
                    "/export — выгрузить архив памяти\n"
                    "Просто пиши — буду отвечать и запоминать факты."
                , reply_markup=main_keyboard())
        elif data == "action_demo":
            if cb.message:
                await cb.message.answer(
                    "Демо: расскажи пару фактов о себе — покажу их в /profile. "
                    "Можно сыграть в кости: скажи 'давай играть'."
                , reply_markup=main_keyboard())
        elif data in {"game_throw", "game_change", "game_stop"}:
            if cb.message is None or cb.message.chat is None:
                return
            user_id = cb.message.chat.id
            lock = get_user_lock(user_id)
            async with lock:
                st = ctx.memory_store.load_user(user_id)
                if not st.game.active and data != "game_change":
                    await cb.message.answer("Игра не запущена. Скажи 'давай играть'.", reply_markup=main_keyboard())
                    return

                if data == "game_throw":
                    # Бросок бота текущей emoji
                    emoji = st.game.emoji or pick_game_emoji(ctx.config.game_emojis, None)
                    dice_msg = await cb.message.answer_dice(emoji=emoji)
                    st.game.emoji = emoji
                    st.game.last_bot_roll = dice_msg.dice.value if dice_msg and dice_msg.dice else None
                    st.game.phase = "waiting_user"
                    ctx.memory_store.save_user(user_id, st.history, st.memories, st.game, st.profile)
                    await cb.message.answer("Бросил! Твой ход.", reply_markup=game_keyboard(st.game.emoji))

                elif data == "game_change":
                    st.game.emoji = next_game_emoji(ctx.config.game_emojis, st.game.emoji)
                    ctx.memory_store.save_user(user_id, st.history, st.memories, st.game, st.profile)
                    await cb.message.answer(f"Режим: {st.game.emoji}", reply_markup=game_keyboard(st.game.emoji))

                elif data == "game_stop":
                    st.game.active = False
                    st.game.phase = "idle"
                    ctx.memory_store.save_user(user_id, st.history, st.memories, st.game, st.profile)
                    await cb.message.answer("Игра остановлена.", reply_markup=main_keyboard())

    dp.callback_query.register(_callbacks, F.data.startswith("action_"))
    dp.callback_query.register(_callbacks, F.data.startswith("game_"))

    async def _chat(m: Message):
        await on_message(
            m,
            query_rewrite_chain,
            extractor_chain,
            extractor_parser,
            repair_chain,
            validator_chain,
            game_tool_chain,
            game_intent_chain,
            game_intent_parser,
            game_intent_repair_chain,
            game_emoji_chain,
            game_reply_chain,
            ctx,
            doc_service,
            summarizer_chain,
        )

    dp.message.register(_chat, F.text | F.dice)

    return bot, dp, ctx, doc_service


async def main():
    bot, dp, ctx, _ = create_app()
    ctx.logger.info("Bot started.")
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
