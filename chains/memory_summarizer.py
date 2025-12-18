from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama

SUMMARY_TEMPLATE = """
Ты — ассистент, который сжимает память пользователя.
Тебе даны короткие факты. Объедини их в компактный конспект 3-6 предложений.
Пиши по-русски, без повторов и воды. Сохрани важные детали.

Факты:
{facts}
""".strip()


def build_memory_summarizer(llm):
    tmpl = PromptTemplate.from_template(SUMMARY_TEMPLATE)
    return tmpl | llm
