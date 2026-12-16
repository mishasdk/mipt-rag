"""Агент «Поиск и ответы»: локальные фрагменты + внешний источник -> ответ со ссылками или отказ."""

import json
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from time import perf_counter

from ..data import DocumentLocation, Fragment, FragmentIndex
from ..logger import elapsed_ms
from ..rag import FragmentIndexRetriever, RagRetriever
from .config import AgentSettings
from .contracts import (
    Citation,
    ExternalFragment,
    ExternalSearch,
    SearchMethod,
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


class RetrieverUnavailableError(RuntimeError):
    """Запрошенный способ поиска (`rag` или `bm25`) не подключён."""

    def __init__(self, method: SearchMethod) -> None:
        self.method = method
        label = "BM25" if method == "bm25" else "RAG"
        super().__init__(f"Поиск {label} не подключён")


def _as_retriever(source: RagRetriever | FragmentIndex | None) -> RagRetriever | None:
    if source is None:
        return None
    if callable(getattr(source, "retrieve", None)):
        return source  # type: ignore[return-value]
    if callable(getattr(source, "search", None)):
        return FragmentIndexRetriever(source)  # type: ignore[arg-type]
    raise TypeError(f"Ожидался RagRetriever или FragmentIndex, получено {type(source).__name__}")


class RagSearchAgent:
    """Реализация контракта SearchAgent с поддержкой режимов `rag` и `bm25`."""

    def __init__(
        self,
        retriever: RagRetriever | FragmentIndex | None,
        llm: LLMClient,
        external: ExternalSearch | None = None,
        settings: AgentSettings | None = None,
        *,
        bm25_retriever: RagRetriever | FragmentIndex | None = None,
    ) -> None:
        self._retriever = _as_retriever(retriever)
        self._bm25_retriever = _as_retriever(bm25_retriever)
        self._llm = llm
        self._external = external
        self._settings = settings or AgentSettings()

    def _select_retriever(self, method: SearchMethod) -> RagRetriever:
        if method == "rag":
            if self._retriever is None:
                raise RetrieverUnavailableError("rag")
            return self._retriever
        if method == "bm25":
            if self._bm25_retriever is None:
                raise RetrieverUnavailableError("bm25")
            return self._bm25_retriever
        raise ValueError(f"Неизвестный метод поиска: {method!r}")

    def query(self, request: SearchRequest) -> SearchResponse:
        started = perf_counter()
        logger.info("search.started", extra={"fields": {
            "corpus_id": request.corpus_id, "allow_external": request.allow_external,
            "method": request.method,
        }})
        response = self._query(request)
        logger.info("search.completed", extra={"fields": {
            "refused": response.refused, "citations": len(response.citations),
            "duration_ms": elapsed_ms(started),
        }})
        return response

    def _query(self, request: SearchRequest) -> SearchResponse:
        question = request.message.strip()
        if not question:
            return _refusal()

        retriever = self._select_retriever(request.method)
        model = (request.model or "").strip() or None

        # 1. Сначала отвечаем только по локальному корпусу.
        local = retriever.retrieve(
            request.corpus_id, question, limit=self._settings.local_top_k
        )
        local_result = self._answer(question, self._build_sources(local, []), model=model)
        if (not local_result.response.refused and local_result.complete) or not request.allow_external:
            return local_result.response

        # 2. Локально ответа нет или он неполный — идём во внешний источник.
        #    Локальные фрагменты остаются в контексте, чтобы собрать ответ из обоих.
        started = perf_counter()
        external = self._search_external(question, model=model)
        logger.info("search.external", extra={"fields": {
            "fragments": len(external), "duration_ms": elapsed_ms(started),
        }})
        if not external:
            return local_result.response
        try:
            combined = self._answer(question, self._build_sources(local, external), model=model)
        except LLMError:
            if local_result.response.refused:
                raise
            logger.warning("search.combined_failed", exc_info=True)
            return local_result.response
        if combined.response.refused and not local_result.response.refused:
            return local_result.response
        return combined.response

    def _complete(
        self,
        messages: Sequence[ChatMessage],
        *,
        json_output: bool = False,
        model: str | None = None,
    ) -> str:
        if model is None:
            return self._llm.complete(messages, json_output=json_output)
        return self._llm.complete(messages, json_output=json_output, model=model)

    def _answer(
        self, question: str, sources: list[_Source], *, model: str | None = None
    ) -> _AnswerResult:
        if not sources:
            return _AnswerResult(_refusal(), complete=False)
        raw = self._complete(_answer_messages(question, sources), json_output=True, model=model)
        return _parse_answer(raw, {source.id: source for source in sources})

    def _search_external(
        self, question: str, *, model: str | None = None
    ) -> list[ExternalFragment]:
        """Внешний поиск. Любой сбой не мешает ответу по локальной базе."""
        if self._external is None:
            return []
        queries = self._external_queries(question, model=model)
        limit = self._settings.external_top_k
        per_query = limit if len(queries) == 1 else max(2, limit)

        batches: list[list[ExternalFragment]] = []
        for query in queries:
            try:
                found = list(self._external.search(query, limit=per_query))
            except Exception:  # noqa: BLE001 — внешний источник не должен ронять ответ
                logger.warning("search.external_failed", exc_info=True)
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

    def _external_queries(self, question: str, *, model: str | None = None) -> list[str]:
        """Поисковые запросы для внешнего источника строятся только из вопроса пользователя."""
        if not self._settings.rewrite_external_query:
            return [question]
        try:
            raw = self._complete(
                [
                    {"role": "system", "content": EXTERNAL_QUERY_SYSTEM_PROMPT},
                    {"role": "user", "content": question},
                ],
                model=model,
            )
        except LLMError:
            logger.warning("search.rewrite_failed", exc_info=True)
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
        logger.warning("search.invalid_json")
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
            logger.debug("search.claim_dropped")
            continue
        texts.append(text)
        citations += [Citation(claim=text, source=ref) for ref in refs]

    if not texts:
        return _AnswerResult(_refusal(), complete=False)
    response = SearchResponse(
        message=_join_claims(texts), refused=False, citations=tuple(citations)
    )
    return _AnswerResult(response, complete=complete)
