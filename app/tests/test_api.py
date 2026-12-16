import sys
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock
from uuid import uuid4
from zipfile import ZipFile

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import Corpus, CorpusManager, Document, DocumentLocation, Fragment, FragmentIndex, IndexFailure, IndexReport
from src.main import create_app
from src.search import Citation, InvalidModelError, LLMError, SearchRequest, SearchResponse, WebSource


class MemoryCorpora:
    def __init__(self):
        self.corpora = {}
        self.documents = {}

    def create_corpus(self, name):
        corpus = Corpus(uuid4().hex, name)
        self.corpora[corpus.id] = corpus
        self.documents[corpus.id] = {}
        return corpus

    def get_corpus(self, corpus_id):
        return self.corpora.get(corpus_id)

    def list_corpora(self):
        return list(self.corpora.values())

    def rename_corpus(self, corpus_id, name):
        if corpus_id not in self.corpora:
            raise KeyError("Корпус не найден")

        self.corpora[corpus_id] = Corpus(corpus_id, name)
        return self.corpora[corpus_id]

    def delete_corpus(self, corpus_id):
        if self.corpora.pop(corpus_id, None) is None:
            raise KeyError("Корпус не найден")

        del self.documents[corpus_id]

    def add_document(self, corpus_id, filename, content):
        document = Document(uuid4().hex, corpus_id, filename, "pending")
        self.documents[corpus_id][document.id] = document, content
        return document

    def list_documents(self, corpus_id):
        return [doc for doc, _ in self.documents[corpus_id].values()]

    def get_document(self, corpus_id, document_id):
        record = self.documents.get(corpus_id, {}).get(document_id)
        return record[0] if record else None

    def read_document(self, corpus_id, document_id):
        return self.documents[corpus_id][document_id][1]

    def replace_document(self, corpus_id, document_id, filename, content):
        document = self.get_document(corpus_id, document_id)
        if document is None:
            raise KeyError("Документ не найден")

        document = replace(document, filename=filename, index_status="pending", index_error=None)
        self.documents[corpus_id][document_id] = document, content
        return document

    def delete_document(self, corpus_id, document_id):
        if self.documents.get(corpus_id, {}).pop(document_id, None) is None:
            raise KeyError("Документ не найден")


class RecordingAgent:
    def __init__(self):
        self.requests = []
        self.answer = SearchResponse("Нет подтверждения.", True)

    def query(self, request):
        self.requests.append(request)
        return self.answer


class ApiTests(unittest.TestCase):
    base = "/api/v1/corpora"

    def setUp(self):
        self.manager = MemoryCorpora()
        self.agent = RecordingAgent()

        app = create_app(corpus_manager=self.manager, search_agent=self.agent)
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def create_corpus(self, name="Регламенты"):
        result = self.client.post(self.base, json={"name": name})
        self.assertEqual(result.status_code, 201)
        return result.json()["id"]

    def test_corpus_lifecycle(self):
        self.assertEqual(self.client.get(self.base).json(), [])
        corpus_id = self.create_corpus("  Регламенты  ")
        url = f"{self.base}/{corpus_id}"
        corpus = {"id": corpus_id, "name": "Регламенты"}
        self.assertEqual(self.client.get(self.base).json(), [corpus])
        self.assertEqual(self.client.get(url).json(), corpus)

        self.assertEqual(self.client.patch(url, json={"name": "Архив"}).json(), dict(corpus, name="Архив"))
        self.assertEqual(self.client.get(url + "/documents").json(), [])
        self.assertEqual(self.client.delete(url).status_code, 204)

        for result in (
            self.client.get(url),
            self.client.delete(url),
            self.client.get(url + "/documents"),
            self.client.patch(url, json={"name": "Архив"}),
        ):
            self.assertEqual(result.status_code, 404)

    def test_document_lifecycle_and_isolation(self):
        corpus_id = self.create_corpus()
        docs = f"{self.base}/{corpus_id}/documents"
        other_docs = f"{self.base}/{self.create_corpus('Другой')}/documents"
        fixture = Path(__file__).resolve().parents[2] / "data/Dataset_A.zip"
        with ZipFile(fixture) as archive:
            content = archive.read("Dataset_A/documents/A-HR-001.docx")

        uploaded = self.client.post(docs, files={"file": ("Правила.docx", content)})
        self.assertEqual(uploaded.status_code, 201)
        document = uploaded.json()
        self.assertEqual(document["index_status"], "pending")

        doc_id = document["id"]
        url = f"{docs}/{doc_id}"
        self.assertEqual(self.client.get(docs).json(), [document])
        self.assertEqual(self.client.get(url).json(), document)

        original = self.client.get(url + "/content")
        self.assertEqual(original.content, content)
        self.assertIn("wordprocessingml", original.headers["content-type"])
        self.assertIn("filename*=UTF-8''%", original.headers["content-disposition"])

        foreign = f"{other_docs}/{doc_id}"
        for result in (
            self.client.get(foreign),
            self.client.get(foreign + "/content"),
            self.client.put(foreign, files={"file": ("other.txt", b"other")}),
            self.client.delete(foreign),
        ):
            self.assertEqual(result.status_code, 404)

        updated = self.client.put(url, files={"file": ("revision.txt", b"revised")})
        self.assertEqual(updated.json(), dict(document, filename="revision.txt"))
        self.assertEqual(self.client.get(url + "/content").content, b"revised")

        deleted = self.client.delete(url)
        self.assertEqual((deleted.status_code, deleted.content), (204, b""))
        self.assertEqual(self.client.get(url + "/content").status_code, 404)
        self.assertEqual(self.client.get(docs).json(), [])

    def test_search_contract(self):
        corpus_id = self.create_corpus()
        url = "/api/v1/search"
        body = {"corpus_id": corpus_id, "message": "  Какой срок?  "}
        refused = self.client.post(url, json=body)
        self.assertEqual(refused.status_code, 200)
        self.assertEqual(refused.json(), {"message": "Нет подтверждения.", "refused": True, "citations": []})
        self.assertEqual(self.agent.requests, [SearchRequest("Какой срок?", corpus_id, False)])

        self.agent.answer = SearchResponse("Пять дней.", False, (
            Citation("Пять дней.", DocumentLocation(corpus_id, "doc", "Сроки.docx", "п. 2")),
            Citation("Пять дней.", WebSource("https://example.org/rules", "Правила")),
        ))

        answer = self.client.post(
            url,
            json=dict(body, allow_external=True, method="bm25", model="  google/gemini-2.5-flash  "),
        ).json()
        self.assertEqual(
            self.agent.requests[-1],
            SearchRequest("Какой срок?", corpus_id, True, "bm25", "google/gemini-2.5-flash"),
        )
        self.assertFalse(answer["refused"])
        self.assertEqual(answer["citations"][0]["source"]["locator"], "п. 2")
        self.assertEqual(answer["citations"][1]["source"]["url"], "https://example.org/rules")

        self.assertEqual(self.client.post(url, json=dict(body, corpus_id="missing")).status_code, 404)
        self.assertEqual(len(self.agent.requests), 2)

        def reject_model(request):
            raise InvalidModelError(request.model or "", ("openai/gpt-4o-mini",))

        self.agent.query = reject_model
        bad_model = self.client.post(url, json=dict(body, model="bad/model"))
        self.assertEqual(bad_model.status_code, 400)
        self.assertIn("bad/model", bad_model.json()["detail"])

        def fail_llm(request):
            raise LLMError("upstream 403")

        self.agent.query = fail_llm
        upstream = self.client.post(url, json=body)
        self.assertEqual(upstream.status_code, 502)
        self.assertIn("upstream 403", upstream.json()["detail"])

    def test_bad_inputs(self):
        doc_url = f"{self.base}/{self.create_corpus()}/documents"
        response = self.client.post(doc_url, files={"file": ("file.exe", b"1")})
        self.assertEqual(response.status_code, 415)
        self.assertEqual(self.client.get(doc_url).json(), [])

        self.assertEqual(self.client.post(doc_url).status_code, 422)
        self.assertEqual(self.client.post(self.base, json={"name": " "}).status_code, 422)
        self.assertEqual(self.client.post("/api/v1/search", json={"message": " ", "corpus_id": "id"}).status_code, 422)

    def test_unavailable_component(self):
        with TestClient(create_app()) as client:
            self.assertEqual(client.get("/api/v1/health").json(), {"status": "ok"})
            self.assertEqual(client.get(self.base).status_code, 503)

        with TestClient(create_app(corpus_manager=self.manager)) as client:
            response = client.post("/api/v1/search", json={"message": "Вопрос", "corpus_id": "id"})
            self.assertEqual(response.status_code, 503)
            self.assertEqual(response.json()["detail"], "Модуль поиска не подключён")

    def test_ingest_archive(self):
        corpus_id = self.create_corpus()
        url = f"{self.base}/{corpus_id}/documents/archive"
        seen = {}

        def ingest_archive(target_id, archive):
            seen["corpus_id"] = target_id
            seen["name"] = Path(archive).name
            seen["size"] = Path(archive).stat().st_size
            return IndexReport(1, (IndexFailure("bad.txt", "пусто"),))

        self.manager.ingest_archive = ingest_archive
        response = self.client.post(url, files={"file": ("корпус.zip", b"zip-bytes")})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {"indexed_documents": 1, "failures": [{"filename": "bad.txt", "reason": "пусто"}]},
        )
        self.assertEqual(seen, {"corpus_id": corpus_id, "name": "корпус.zip", "size": 9})
        self.assertEqual(self.client.post(url, files={"file": ("note.txt", b"text")}).status_code, 415)

        plain = MemoryCorpora()
        with TestClient(create_app(corpus_manager=plain)) as client:
            created = client.post(self.base, json={"name": "Пустой"}).json()["id"]
            rejected = client.post(
                f"{self.base}/{created}/documents/archive",
                files={"file": ("corpus.zip", b"zip-bytes")},
            )
            self.assertEqual(rejected.status_code, 503)
            self.assertEqual(rejected.json()["detail"], "Загрузка архива не подключена")

    def test_archive_progress(self):
        corpus_id = self.create_corpus()
        url = f"{self.base}/{corpus_id}/documents/archive/progress"

        class Progress:
            processed = 2
            total = 5

        self.manager.ingest_progress = lambda corpus_id: Progress()
        response = self.client.get(url)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"processed": 2, "total": 5})

        plain = MemoryCorpora()
        with TestClient(create_app(corpus_manager=plain)) as client:
            created = client.post(self.base, json={"name": "Пустой"}).json()["id"]
            missing = client.get(f"{self.base}/{created}/documents/archive/progress")
            self.assertEqual(missing.status_code, 503)

    def test_archive_only_manager(self):
        manager = Mock(spec=CorpusManager)
        manager.list_documents.return_value = []
        docs = f"{self.base}/archive/documents"
        upload = {"file": ("file.txt", b"content")}

        with TestClient(create_app(corpus_manager=manager)) as client:
            self.assertEqual(client.get(docs).json(), [])
            for response in (
                client.post(docs, files=upload),
                client.put(docs + "/doc", files=upload),
                client.get(docs + "/doc/content"),
                client.delete(docs + "/doc"),
            ):
                self.assertEqual(response.status_code, 503)

    def test_fragment_search_selects_bm25_or_rag(self):
        class RecordingIndex:
            def __init__(self):
                self.calls = []

            def search(self, corpus_id, query, *, limit):
                self.calls.append((corpus_id, query, limit))
                return [
                    Fragment(
                        "chunk-1",
                        "Текст фрагмента",
                        DocumentLocation(corpus_id, "doc", "pay.txt", "Оплата, абз. 1–1"),
                        1.5,
                    )
                ]

        bm25 = RecordingIndex()
        rag = RecordingIndex()
        app = create_app(corpus_manager=self.manager, retriever=rag, baseline=bm25)
        with TestClient(app) as client:
            corpus_id = client.post(self.base, json={"name": "Регламенты"}).json()["id"]
            body = {"corpus_id": corpus_id, "query": "  зарплата  ", "limit": 2}
            lexical = client.post("/api/v1/fragments", json=dict(body, method="bm25"))
            hybrid = client.post("/api/v1/fragments", json=dict(body, method="rag"))
            missing = client.post("/api/v1/fragments", json=dict(body, method="bm25", corpus_id="missing"))

        self.assertEqual(lexical.status_code, 200)
        self.assertEqual(lexical.json()[0]["source"]["locator"], "Оплата, абз. 1–1")
        self.assertEqual(bm25.calls, [(corpus_id, "зарплата", 2)])
        self.assertEqual(rag.calls, [(corpus_id, "зарплата", 2)])
        self.assertEqual(hybrid.json()[0]["text"], "Текст фрагмента")
        self.assertEqual(missing.status_code, 404)

        with TestClient(create_app(corpus_manager=self.manager)) as client:
            corpus_id = client.post(self.base, json={"name": "Пустой"}).json()["id"]
            response = client.post(
                "/api/v1/fragments",
                json={"corpus_id": corpus_id, "query": "вопрос", "method": "rag"},
            )
            self.assertEqual(response.status_code, 503)
            self.assertEqual(response.json()["detail"], "Поиск фрагментов RAG не подключён")

    def test_search_agent_initialization(self):
        retriever = Mock()
        retriever.retrieve.return_value = []
        baseline = Mock(spec=FragmentIndex)
        baseline.search.return_value = []
        app = create_app(corpus_manager=self.manager, retriever=retriever, baseline=baseline)

        with TestClient(app) as client:
            corpus_id = client.post(self.base, json={"name": "Регламенты"}).json()["id"]
            rag_resp = client.post("/api/v1/search", json={"message": "Вопрос", "corpus_id": corpus_id})
            bm25_resp = client.post(
                "/api/v1/search",
                json={"message": "Вопрос", "corpus_id": corpus_id, "method": "bm25"},
            )

        self.assertEqual(rag_resp.status_code, 200)
        self.assertTrue(rag_resp.json()["refused"])
        self.assertEqual(bm25_resp.status_code, 200)
        self.assertTrue(bm25_resp.json()["refused"])
        retriever.retrieve.assert_called_once()
        baseline.search.assert_called_once()

        with TestClient(create_app(corpus_manager=self.manager, retriever=retriever)) as client:
            corpus_id = client.post(self.base, json={"name": "Только RAG"}).json()["id"]
            unavailable = client.post(
                "/api/v1/search",
                json={"message": "Вопрос", "corpus_id": corpus_id, "method": "bm25"},
            )
            self.assertEqual(unavailable.status_code, 503)
            self.assertEqual(unavailable.json()["detail"], "Поиск BM25 не подключён")

    def test_swagger(self):
        self.assertEqual(self.client.get("/docs").status_code, 200)

        document = self.client.get("/openapi.json").json()
        schema = document["paths"]
        self.assertTrue(all(path.startswith("/api/v1/") for path in schema))
        operations = [operation for path in schema.values() for operation in path.values()]
        self.assertEqual(len(operations), 16)
        fragments = schema["/api/v1/fragments"]["post"]
        self.assertEqual(fragments["summary"], "Найти фрагменты")
        body_ref = fragments["requestBody"]["content"]["application/json"]["schema"]["$ref"]
        body_name = body_ref.rsplit("/", 1)[-1]
        self.assertEqual(document["components"]["schemas"][body_name]["properties"]["method"]["enum"], ["bm25", "rag"])
        archive = schema[self.base + "/{corpus_id}/documents/archive"]["post"]
        self.assertEqual(archive["summary"], "Загрузить архив документов")
        self.assertIn("multipart/form-data", archive["requestBody"]["content"])
        for operation in operations:
            self.assertTrue(operation["tags"] and operation["summary"] and operation["description"])

        docs = self.base + "/{corpus_id}/documents"
        self.assertIn("multipart/form-data", schema[docs]["post"]["requestBody"]["content"])
        self.assertNotIn("413", schema[docs]["post"]["responses"])
        self.assertNotIn("content", schema[docs + "/{document_id}"]["delete"]["responses"]["204"])


if __name__ == "__main__":
    unittest.main()
