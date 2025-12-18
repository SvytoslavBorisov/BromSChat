from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableLambda
from prompts import SYSTEM_PROMPT, format_relevant_memories, format_user_profile


def take_last_messages(history, max_n):
    return history[-max_n:] if max_n > 0 else []


def build_query_rewriter(llm):
    template = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """
В?Г·в??< В?Гчв???В?ГёВ?Г?В??в??Г?в??'В?Гёв?? в??Г? В?ГёВ??В?Гчв???В??В?Гчв??'В?ГёВ?? в??Г±В? Г?в?? в?? Г?В?В?Гчв??'В?ГчВ?? В?Гё В?ГєВ??В?Гчв???В??В?Гчв??'В?ГёВ?? В?ГчВ? Г?В?Гёв??'В?ГёВ?? В?Г?В??В??В?Г?В?Г?в??<В?? В?ГёВ? В?ГчВ?? в??Г?В?В?В?Гчв??'В?ГёВ??В?>в???В?Г?В?Г?В?? В?ГёВ??В?Г?В?Г» В?В?.В?Гч.В?Г·.
В?'В?Г? В??в??< В?>В??В?? В? В?Г?В?>в??В?? В? В?Г?В??В?+В?В?>в??'В?Гёв??, В??В??В?Г?В??В??, В?>в??В??В?Г?В??Г?в??<, В?ГчВ??в??'В?Г?в??В?Г?В??В?Г?в??<В??, В?Гчв??'В?Г?В?В?Г?в??В?Г?в??'В?Г?В? Г? В?.В?Г?.В?.
В??В?Г? В??в??'В??В?Гв??Г?в??< В??В?Гё В??В??В?Гчв???В??В?Гчв??'В?ГёВ??, В??В?Г? В??В??В?Г+В?ГёВ?В?>в??Г? В??В?Г?в???в??'В?В??В?Г?в??' В? В?>В?в??'В?Г?В??В?Г? В?>В?В??В??, В??В?Г? В??в??<В??В??В?Г?в??<В??В??В?Гё В?\"В?ГёВ?В?в??'.
                """.strip(),
            ),
            ("human", "{input}"),
        ]
    )
    return template | llm | StrOutputParser()


def build_chat_chain(llm, llm_rewrite, retriever, max_turns, query_rewrite_chain=None):
    rewrite_chain = query_rewrite_chain or build_query_rewriter(llm_rewrite)
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ]
    )
    parser = StrOutputParser()

    def ensure_payload(payload):
        return {
            "input": str(payload.get("input", "")),
            "chat_history": payload.get("chat_history", []) or [],
            "retrieval_query": payload.get("retrieval_query") or payload.get("rewritten"),
            "docs": payload.get("docs"),
            "user_profile": payload.get("user_profile") or [],
        }

    def rewrite(payload):
        text = payload.get("retrieval_query") or payload.get("rewritten")
        if not text:
            try:
                text = rewrite_chain.invoke({"input": payload.get("input", "")})
            except Exception:
                text = payload.get("input", "")
        return {
            "input": payload.get("input", ""),
            "chat_history": payload.get("chat_history", []),
            "retrieval_query": text,
            "docs": payload.get("docs"),
            "user_profile": payload.get("user_profile") or [],
        }

    def retrieve(payload):
        docs = payload.get("docs")
        if docs is None and retriever is not None:
            try:
                docs = retriever.get_relevant_documents(payload.get("retrieval_query") or payload.get("input", ""))
            except Exception:
                docs = []
        return {
            "input": payload.get("input", ""),
            "chat_history": payload.get("chat_history", []),
            "retrieval_query": payload.get("retrieval_query") or payload.get("input", ""),
            "docs": docs or [],
            "user_profile": payload.get("user_profile") or [],
        }

    def compose(payload):
        docs = payload.get("docs", []) or []
        history = payload.get("chat_history", []) or []
        memories = [getattr(d, "page_content", "") for d in docs if getattr(d, "page_content", "")]
        return {
            "input": payload.get("input", ""),
            "chat_history": take_last_messages(history, max_turns),
            "relevant_memories": format_relevant_memories(memories),
            "user_profile": format_user_profile(payload.get("user_profile") or []),
        }

    return (
        RunnableLambda(ensure_payload)
        | RunnableLambda(rewrite)
        | RunnableLambda(retrieve)
        | RunnableLambda(compose)
        | prompt
        | llm
        | parser
    )
