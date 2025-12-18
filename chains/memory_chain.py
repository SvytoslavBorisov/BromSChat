from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from memory_extractor import EXTRACT_SYSTEM, EXTRACT_USER, REPAIR_SYSTEM, REPAIR_USER, build_output_parser


def build_extractor_chain(llm):
    parser = build_output_parser()
    fmt = parser.get_format_instructions().replace("{", "{{").replace("}", "}}")
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", EXTRACT_SYSTEM + "\n\nФормат вывода:\n" + fmt),
            ("human", EXTRACT_USER),
        ]
    )
    chain = prompt | llm | StrOutputParser()
    return chain, parser


def build_repair_chain(llm):
    prompt = ChatPromptTemplate.from_messages([("system", REPAIR_SYSTEM), ("human", REPAIR_USER)])
    return prompt | llm | StrOutputParser()


def build_validator_chain(llm):
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """
Ты проверяешь, является ли текст фактом о пользователе, который стоит сохранить надолго.
Отвечай строго YES или NO, без пояснений.
                """.strip(),
            ),
            (
                "human",
                """
Факт: {fact}

Я правильно понял, что это факт о пользователе, который стоит запомнить навсегда?
Ответ: YES или NO.
                """.strip(),
            ),
        ]
    )
    return prompt | llm | StrOutputParser()
