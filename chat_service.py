import asyncio
from langchain.memory import ConversationBufferMemory
from langchain_core.messages import AIMessage, HumanMessage
from chains.chat_chain import build_chat_chain


async def generate_chat_reply(ctx, *, st, user_text, retrieval_query, retriever, docs, query_rewrite_chain=None):
    mem = ConversationBufferMemory(return_messages=True, memory_key="chat_history")
    mem.chat_memory.messages = list(st.history)
    mem.chat_memory.add_message(HumanMessage(content=user_text))
    chat_chain = build_chat_chain(
        ctx.llm["chat"],
        ctx.llm["rewrite"],
        retriever,
        ctx.config.max_turns_in_prompt,
        query_rewrite_chain=query_rewrite_chain,
    )
    payload = {
        "input": user_text,
        "chat_history": mem.chat_memory.messages,
        "retrieval_query": retrieval_query,
        "rewritten": retrieval_query,
        "docs": list(docs or []),
        "user_profile": st.profile or [],
    }
    answer = await asyncio.to_thread(chat_chain.invoke, payload)
    mem.chat_memory.add_message(AIMessage(content=answer))
    return answer, mem.chat_memory.messages
