"""Агент «Поиск и ответы»: локальные фрагменты + внешний источник -> ответ со ссылками или отказ."""

import json
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass

from ..data import DocumentLocation, Fragment
from ..rag import RagRetriever
from .config import AgentSettings
from .contracts import (
    Citation,
    ExternalFragment,
    ExternalSearch,
    SearchRequest,
    SearchResponse,
    WebSource,
)
from .llm import ChatMessage, LLMClient, LLMError
from .prompts import (
    ANSWER_SYSTEM_PROMPT,
    ANSWER_USER_TEMPLATE,
    EXTERNAL_QUERY_SYSTEM_PROMPT,
)

logger = logging.getLogger(__name__)

REFUSAL_MESSAGE = (
    "В найденных источниках недостаточно сведений, чтобы ответить на этот вопрос."
)

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class _Source:
    id: str
    text: str
    ref: DocumentLocation | WebSource
    label: str


class RagSearchAgent:
    """Реализация контракта SearchAgent."""

    def __init__(
        self,
        retriever: RagRetriever,
        llm: LLMClient,
        external: ExternalSearch | None = None,
        settings: AgentSettings | None = None,
    ) -> None:
        self._retriever = retriever
        self._llm = llm
        self._external = external
        self._settings = settings or AgentSettings()

    def query(self, request: SearchRequest) -> SearchResponse:
        question = request.message.strip()
        if not question:
            return _refusal()

        # 1. Сначала отвечаем только по локальному корпусу.
        local = self._retriever.retrieve(
            request.corpus_id, question, limit=self._settings.local_top_k
        )
        response = self._answer(question, self._build_sources(local, []))
        if not response.refused or not request.allow_external:
            return response

        # 2. Локально ответа нет — идём во внешний источник. Локальные фрагменты
        #    остаются в контексте, чтобы ответ можно было собрать из обоих.
        external = self._search_external(question)
        if not external:
            return response
        return self._answer(question, self._build_sources(local, external))

    def _answer(self, question: str, sources: list[_Source]) -> SearchResponse:
        if not sources:
            return _refusal()
        raw = self._llm.complete(_answer_messages(question, sources), json_output=True)
        return _parse_answer(raw, {source.id: source for source in sources})

    def _search_external(self, question: str) -> list[ExternalFragment]:
        """Внешний поиск. Любой сбой не мешает ответу по локальной базе."""
        if self._external is None:
            return []
        try:
            query = self._external_query(question)
            return list(self._external.search(query, limit=self._settings.external_top_k))
        except Exception:  # noqa: BLE001 — внешний источник не должен ронять ответ
            logger.warning("External source failed, keeping local result", exc_info=True)
            return []

    def _external_query(self, question: str) -> str:
        """Поисковый запрос для внешнего источника строится только из вопроса пользователя."""
        if not self._settings.rewrite_external_query:
            return question
        try:
            raw = self._llm.complete(
                [
                    {"role": "system", "content": EXTERNAL_QUERY_SYSTEM_PROMPT},
                    {"role": "user", "content": question},
                ]
            )
        except LLMError:
            logger.warning("Query rewrite failed, using original question", exc_info=True)
            return question
        lines = [line for line in _THINK_RE.sub("", raw).strip().splitlines() if line.strip()]
        rewritten = lines[0].strip().strip("\"'«»") if lines else ""
        return rewritten if 0 < len(rewritten) <= 200 else question

    def _build_sources(
        self, local: Sequence[Fragment], external: Sequence[ExternalFragment]
    ) -> list[_Source]:
        limit = self._settings.max_fragment_chars
        sources = [
            _Source(
                id=f"L{i}",
                text=fragment.text[:limit],
                ref=fragment.source,
                label=f"{fragment.source.filename}, {fragment.source.locator}",
            )
            for i, fragment in enumerate(local, start=1)
            if fragment.text.strip()
        ]
        sources += [
            _Source(
                id=f"W{i}",
                text=fragment.text[:limit],
                ref=fragment.source,
                label=f"Википедия: {fragment.source.title or fragment.source.url}",
            )
            for i, fragment in enumerate(external, start=1)
            if fragment.text.strip()
        ]
        return sources


def _refusal() -> SearchResponse:
    return SearchResponse(message=REFUSAL_MESSAGE, refused=True)


def _escape(text: str) -> str:
    # Не даём тексту документа закрыть блок источника и выдать себя за инструкцию.
    return text.replace("<source", "&lt;source").replace("</source", "&lt;/source")


def _answer_messages(question: str, sources: Sequence[_Source]) -> list[ChatMessage]:
    blocks = "\n\n".join(
        f'<source id="{s.id}" title="{_escape(s.label)}">\n{_escape(s.text)}\n</source>'
        for s in sources
    )
    return [
        {"role": "system", "content": ANSWER_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": ANSWER_USER_TEMPLATE.format(sources=blocks, question=question),
        },
    ]


def _extract_json(raw: str) -> dict | None:
    text = _THINK_RE.sub("", raw)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def _parse_answer(raw: str, sources: dict[str, _Source]) -> SearchResponse:
    data = _extract_json(raw)
    if data is None:
        logger.warning("LLM answer is not valid JSON, refusing: %.200s", raw)
        return _refusal()
    if data.get("answerable") is False:
        return _refusal()

    claims_raw = data.get("claims")
    if not isinstance(claims_raw, list):
        return _refusal()

    texts: list[str] = []
    citations: list[Citation] = []
    for item in claims_raw:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text") or "").strip()
        ids = item.get("sources") or []
        if isinstance(ids, str):
            ids = [ids]
        refs = []
        for source_id in ids:
            key = str(source_id).strip().strip("[]").upper()
            if key in sources and sources[key].ref not in refs:
                refs.append(sources[key].ref)
        if not text or not refs:
            # Утверждение без проверяемой ссылки в ответ не попадает.
            logger.info("Dropping unsupported claim: %.200s", text)
            continue
        texts.append(text)
        citations += [Citation(claim=text, source=ref) for ref in refs]

    if not texts:
        return _refusal()
    return SearchResponse(message=" ".join(texts), refused=False, citations=tuple(citations))
