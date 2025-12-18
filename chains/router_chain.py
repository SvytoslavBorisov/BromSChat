from __future__ import annotations

from typing import Literal

from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field, validator


@tool
def start_dice_game(reason: str = "") -> str:
    """Запускает стикер-игру, использовать только если пользователь явно просит поиграть."""
    return "start"


class IntentResult(BaseModel):
    intent: Literal["start", "stop", "none"] = Field(..., description="Намерение пользователя")

    @validator("intent", pre=True)
    def _normalize(cls, v):  # noqa: B902
        return str(v).strip().lower()


def build_intent_parser() -> PydanticOutputParser:
    return PydanticOutputParser(pydantic_object=IntentResult)


INTENT_REPAIR_SYSTEM = """
Тебе дали текст, который должен соответствовать JSON-ответу с полем intent.
Верни ВАЛИДНЫЙ JSON строго вида {"intent": "start|stop|none"}. Без пояснений.
Если непонятно — верни {"intent": "none"}.
""".strip()


INTENT_REPAIR_USER = """
Текст:
{text}
""".strip()


def build_intent_repair_chain(llm: ChatOllama):
    prompt = ChatPromptTemplate.from_messages([
        ("system", INTENT_REPAIR_SYSTEM),
        ("human", INTENT_REPAIR_USER),
    ])
    return prompt | llm | StrOutputParser()


def build_game_intent_chain(llm: ChatOllama):
    parser = build_intent_parser()
    fmt = parser.get_format_instructions().replace("{", "{{").replace("}", "}}")
    human = (
        """
Активна ли сейчас игра: {active}
Сообщение: {text}

Формат:
        """.strip()
        + "\n"
        + fmt
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """
 Ты определяешь намерение пользователя насчёт игры в стикер-игру (dice) в Telegram.
 Ответь одним словом: start, stop или none. Без пояснений и форматирования.
                """.strip(),
            ),
            ("human", human),
        ]
    )
    chain = prompt | llm | StrOutputParser()
    repair_chain = build_intent_repair_chain(llm)
    return chain, parser, repair_chain


def build_game_tool_chain(llm: ChatOllama):
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """
Ты решаешь, запускать ли стикер-игру (dice) в Telegram.
- Вызывай инструмент start_dice_game только если пользователь явно просит поиграть или кидает стикер-кубик/мяч.
- Не запускай игру сам, если в сообщении нет запроса.
- Если уверенности нет, ничего не вызывай.
                """.strip(),
            ),
            (
                "human",
                """
Игра активна сейчас: {active}
Сообщение: {text}
                """.strip(),
            ),
        ]
    )
    return prompt | llm.bind_tools([start_dice_game])


def build_game_emoji_chain(llm: ChatOllama):
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """
Твоя задача — выбрать единственный emoji игры (🎲, 🏀, ⚽, 🎯, 🎳, 🎰) по тексту пользователя.
- Если явно упомянуто: футбол/football → ⚽, баскетбол/basketball → 🏀, дартс/мишень → 🎯, боулинг → 🎳, казино/слоты/автомат → 🎰.
- Иначе оставь 🎲.
Ответь только одним emoji из списка, без текста.
                """.strip(),
            ),
            (
                "human",
                """
Текст: {text}
Активная emoji сейчас: {current}
Ответ (только emoji):
                """.strip(),
            ),
        ]
    )
    return prompt | llm | StrOutputParser()


def build_game_reply_chain(llm: ChatOllama):
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """
Ты ведёшь импровизированный диалог во время игры в стикер-игру (dice) в Telegram.
- Отвечай коротко, живо и по-русски.
- Без шаблонов, без повторяющихся фраз.
- Учитывай фазу: start (приглашаешь и кидаешь первым), turn (продолжаешь игру), stop (завершаешь по просьбе).
- Можно шутить, реагировать на текст пользователя и упоминать стикеры-кубики/мячики.
- Не описывай правила, просто играй.
 - Описывай результат своих бросков и бросков пользователя живо и смешно ("забил/не забил", "попал/мимо", "страйк/промах") в зависимости от emoji.
                """.strip(),
            ),
            (
                "human",
                """
Фаза: {phase}
Эмодзи игры: {emoji}
Сообщение пользователя: {user_text}
Бросок бота (0 если ещё нет): {bot_roll}
Бросок пользователя (0 если ещё нет): {user_roll}
Итог (user_win | bot_win | draw | unknown): {outcome}
Ответ:
                """.strip(),
            ),
        ]
    )
    return prompt | llm | StrOutputParser()


def parse_intent(raw_text: str, parser: PydanticOutputParser, repair_chain=None) -> IntentResult | None:
    try:
        return parser.parse(raw_text)
    except Exception:
        if repair_chain is None:
            return None
        try:
            fixed = repair_chain.invoke({"text": raw_text})
            return parser.parse(fixed)
        except Exception:
            return None