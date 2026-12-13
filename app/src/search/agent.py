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
_INLINE_SOURCE_RE = re.compile(
    r"\s*[\(\[]\s*[LW]\d+(?:\s*[,;]\s*[LW]\d+)*\s*[\)\]]", re.IGNORECASE
)
_LIST_PREFIX_RE = re.compile(r"^(?:[-*•–—]\s+|\d+[.)]\s+)")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([.,;:!?])")
_META_REFUSAL_RE = re.compile(
    r"(?:в\s+(?:предоставленных\s+|найденных\s+|доступных\s+)?"
    r"(?:источниках|документах|фрагментах|тексте)\s+"
    r"(?:не\s+(?:указан[оаы]?|содержится|приведен[оаы]?|представлен[оаы]?|найден[оаы]?|описан[оаы]?)"
    r"|нет\s+(?:сведений|информации|данных)"
    r"|отсутству(?:ет|ют)\s+(?:сведения|информация|данные)))"
    r"|(?:не\s+(?:указан[оаы]?|представлен[оаы]?|содержится|найден[оаы]?)\s+в\s+"
    r"(?:предоставленных\s+|найденных\s+|доступных\s+)?(?:источниках|документах|фрагментах))",
    re.IGNORECASE,
)
_TERMINAL_PUNCT = (".", "!", "?", "…", ";", ":")
_MAX_EXTERNAL_QUERIES = 3


@dataclass(frozen=True)
class _Source:
    id: str
    text: str
    ref: DocumentLocation | WebSource
    label: str


@dataclass(frozen=True)
class _AnswerResult:
    response: SearchResponse
    complete: bool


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
        local_result = self._answer(question, self._build_sources(local, []))
        if (not local_result.response.refused and local_result.complete) or not request.allow_external:
            return local_result.response

        # 2. Локально ответа нет или он неполный — идём во внешний источник.
        #    Локальные фрагменты остаются в контексте, чтобы собрать ответ из обоих.
        external = self._search_external(question)
        if not external:
            return local_result.response
        combined = self._answer(question, self._build_sources(local, external))
        if combined.response.refused and not local_result.response.refused:
            return local_result.response
        return combined.response

    def _answer(self, question: str, sources: list[_Source]) -> _AnswerResult:
        if not sources:
            return _AnswerResult(_refusal(), complete=False)
        raw = self._llm.complete(_answer_messages(question, sources), json_output=True)
        return _parse_answer(raw, {source.id: source for source in sources})

    def _search_external(self, question: str) -> list[ExternalFragment]:
        """Внешний поиск. Любой сбой не мешает ответу по локальной базе."""
        if self._external is None:
            return []
        queries = self._external_queries(question)
        limit = self._settings.external_top_k
        per_query = limit if len(queries) == 1 else max(2, limit)

        batches: list[list[ExternalFragment]] = []
        for query in queries:
            try:
                found = list(self._external.search(query, limit=per_query))
            except Exception:  # noqa: BLE001 — внешний источник не должен ронять ответ
                logger.warning("External source failed for query %r, keeping local result", query, exc_info=True)
                continue
            if found:
                batches.append(found)

        # Берём результаты по кругу из каждого подзапроса, чтобы при сравнении понятий
        # (например, A и B) в контекст попали статьи про оба понятия.
        merged: list[ExternalFragment] = []
        seen_urls: set[str] = set()
        for rank in range(per_query):
            for batch in batches:
                if rank >= len(batch):
                    continue
                fragment = batch[rank]
                if fragment.source.url in seen_urls:
                    continue
                seen_urls.add(fragment.source.url)
                merged.append(fragment)
                if len(merged) >= limit:
                    return merged
        return merged

    def _external_queries(self, question: str) -> list[str]:
        """Поисковые запросы для внешнего источника строятся только из вопроса пользователя."""
        if not self._settings.rewrite_external_query:
            return [question]
        try:
            raw = self._llm.complete(
                [
                    {"role": "system", "content": EXTERNAL_QUERY_SYSTEM_PROMPT},
                    {"role": "user", "content": question},
                ]
            )
        except LLMError:
            logger.warning("Query rewrite failed, using original question", exc_info=True)
            return [question]

        cleaned = _THINK_RE.sub("", raw).strip()
        queries: list[str] = []
        seen: set[str] = set()
        for line in cleaned.splitlines():
            candidate = _LIST_PREFIX_RE.sub("", line.strip()).strip().strip("\"'«».,;")
            if not candidate or len(candidate) > 120:
                continue
            key = candidate.lower()
            if key not in seen:
                seen.add(key)
                queries.append(candidate)
            if len(queries) >= _MAX_EXTERNAL_QUERIES:
                break
        return queries or [question]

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


def _clean_claim_text(text: str) -> str:
    cleaned = _INLINE_SOURCE_RE.sub("", text)
    cleaned = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", cleaned)
    return " ".join(cleaned.split())


def _join_claims(texts: Sequence[str]) -> str:
    if len(texts) <= 1:
        return texts[0] if texts else ""
    parts: list[str] = []
    for idx, text in enumerate(texts):
        if idx < len(texts) - 1 and not text.endswith(_TERMINAL_PUNCT):
            parts.append(f"{text}.")
        else:
            parts.append(text)
    return " ".join(parts)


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


def _parse_answer(raw: str, sources: dict[str, _Source]) -> _AnswerResult:
    data = _extract_json(raw)
    if data is None:
        logger.warning("LLM answer is not valid JSON, refusing: %.200s", raw)
        return _AnswerResult(_refusal(), complete=False)
    if data.get("answerable") is False:
        return _AnswerResult(_refusal(), complete=False)

    claims_raw = data.get("claims")
    if not isinstance(claims_raw, list):
        return _AnswerResult(_refusal(), complete=False)

    complete = data.get("complete") is not False
    texts: list[str] = []
    citations: list[Citation] = []
    for item in claims_raw:
        if not isinstance(item, dict):
            continue
        text = _clean_claim_text(str(item.get("text") or "").strip())
        ids = item.get("sources") or []
        if isinstance(ids, str):
            ids = [ids]
        refs = []
        for source_id in ids:
            key = str(source_id).strip().strip("[]").upper()
            if key in sources and sources[key].ref not in refs:
                refs.append(sources[key].ref)
        if not text or not refs or _META_REFUSAL_RE.search(text):
            # Утверждение без проверяемой ссылки или мета-отказ в ответ не попадает.
            logger.info("Dropping unsupported or refusal claim: %.200s", text)
            continue
        texts.append(text)
        citations += [Citation(claim=text, source=ref) for ref in refs]

    if not texts:
        return _AnswerResult(_refusal(), complete=False)
    response = SearchResponse(
        message=_join_claims(texts), refused=False, citations=tuple(citations)
    )
    return _AnswerResult(response, complete=complete)
