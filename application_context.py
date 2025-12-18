import logging
from dataclasses import dataclass

from langchain_ollama import ChatOllama, OllamaEmbeddings

from config import Config
from memory_store import JsonStateStore


@dataclass
class ApplicationContext:
    llm: dict
    memory_store: JsonStateStore
    vectorstore: OllamaEmbeddings
    config: Config
    logger: logging.Logger
