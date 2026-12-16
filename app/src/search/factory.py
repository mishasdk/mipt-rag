"""Сборка модуля «Поиск и ответы» из переменных окружения."""

import os

from ..data import FragmentIndex
from ..rag import RagRetriever
from .agent import RagSearchAgent
from .config import AgentSettings, LLMSettings, WikipediaSettings
from .contracts import ExternalSearch, SearchComponents
from .llm import LLMClient, OpenAICompatibleLLM
from .wikipedia import WikipediaSearch


def build_external_search() -> ExternalSearch | None:
    """EXTERNAL_SOURCE=wikipedia (по умолчанию) или none."""
    kind = (os.environ.get("EXTERNAL_SOURCE") or "wikipedia").strip().lower()
    if kind in {"", "none", "off", "disabled"}:
        return None
    if kind == "wikipedia":
        return WikipediaSearch(WikipediaSettings.from_env())
    raise ValueError(f"Unknown EXTERNAL_SOURCE: {kind}")


def build_search_components(
    retriever: RagRetriever | FragmentIndex | None = None,
    *,
    bm25_retriever: RagRetriever | FragmentIndex | None = None,
    llm: LLMClient | None = None,
    external: ExternalSearch | None = None,
) -> SearchComponents:
    agent = RagSearchAgent(
        retriever=retriever,
        bm25_retriever=bm25_retriever,
        llm=llm or OpenAICompatibleLLM(LLMSettings.from_env()),
        external=external if external is not None else build_external_search(),
        settings=AgentSettings.from_env(),
    )
    return SearchComponents(agent=agent)
