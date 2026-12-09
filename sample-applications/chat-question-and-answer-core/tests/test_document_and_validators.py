# SPDX-FileCopyrightText: (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import io
import types
from pathlib import Path

import pytest
from fastapi import UploadFile


async def test_save_document_writes_upload(tmp_path, mocker):
    from app.config import config
    from app.document import save_document

    mocker.patch.object(config, "_TMP_FILE_PATH", str(tmp_path / "docs"))
    upload = UploadFile(filename="note.txt", file=io.BytesIO(b"hello"))

    path, err = await save_document(upload)

    assert err is None
    assert Path(path).read_bytes() == b"hello"


async def test_save_document_reports_errors(tmp_path, mocker):
    from app.config import config
    from app.document import save_document

    mocker.patch.object(config, "_TMP_FILE_PATH", str(tmp_path))
    upload = UploadFile(filename="note.txt", file=io.BytesIO(b"hello"))
    mocker.patch.object(upload, "read", side_effect=OSError("disk full"))

    path, err = await save_document(upload)

    assert path is None
    assert isinstance(err, OSError)


@pytest.mark.parametrize("suffix, loader", [(".pdf", "PyPDFLoader"), (".docx", "Docx2txtLoader"), (".txt", "TextLoader")])
def test_load_file_document_picks_loader(mocker, suffix, loader):
    from app import document

    fake = mocker.patch.object(document, loader)
    fake.return_value.load.return_value = ["doc"]

    path = Path(f"/tmp/file{suffix.upper()}")
    assert document.load_file_document(path) == ["doc"]
    fake.assert_called_once()
    assert path in fake.call_args.args or fake.call_args.kwargs.get("file_path") == path


def _settings(**overrides):
    values = {
        "MODEL_RUNTIME": "",
        "HF_ACCESS_TOKEN": "",
        "EMBEDDING_MODEL_ID": "embed",
        "RERANKER_MODEL_ID": "rerank",
        "LLM_MODEL_ID": "llm",
        "EMBEDDING_DEVICE": "CPU",
        "RERANKER_DEVICE": "CPU",
        "LLM_DEVICE": "CPU",
        "_ENABLE_RERANK": None,
    }
    values.update(overrides)
    return types.SimpleNamespace(**values)


def test_validators():
    from app.runtime_validators import BackendValidator, OllamaValidator, OpenVINOValidator

    with pytest.raises(NotImplementedError):
        BackendValidator(_settings()).validate()

    settings = _settings()
    OpenVINOValidator(settings).validate()
    assert settings.MODEL_RUNTIME == "openvino" and settings._ENABLE_RERANK is True
    with pytest.raises(ValueError):
        OpenVINOValidator(_settings(LLM_MODEL_ID="")).validate()

    settings = _settings()
    OllamaValidator(settings).validate()
    assert settings.RERANKER_MODEL_ID == "" and settings._ENABLE_RERANK is False
    settings = _settings(RERANKER_MODEL_ID="")
    OllamaValidator(settings).validate()
    assert settings.MODEL_RUNTIME == "ollama" and settings.RERANKER_MODEL_ID == ""
    assert settings._ENABLE_RERANK is False
    with pytest.raises(ValueError):
        OllamaValidator(_settings(LLM_DEVICE="GPU")).validate()
    with pytest.raises(ValueError):
        OllamaValidator(_settings(EMBEDDING_MODEL_ID="")).validate()


class FakeStore:
    """Stands in for the FAISS vector store (docstore, merge_from, delete)."""

    def __init__(self, docs):
        from langchain_core.documents import Document

        self.docstore = types.SimpleNamespace(
            _dict={f"id{i}": Document(page_content=text, metadata={"source": src}) for i, (src, text) in enumerate(docs)}
        )
        self.merged = []
        self.deleted = []

    def merge_from(self, other):
        self.merged.append(other)

    def delete(self, ids):
        self.deleted.extend(ids)
        for key in ids:
            del self.docstore._dict[key]


@pytest.fixture
def chain():
    from app import chain as chain_module
    return chain_module


def test_create_faiss_vectordb_creates_then_merges(mocker, chain):
    from langchain_core.documents import Document

    mocker.patch.object(chain, "vectorstore", None)
    mocker.patch.object(chain, "embedding", "embedding-model", create=True)
    mocker.patch.object(chain, "load_file_document", return_value=[Document(page_content="text", metadata={"source": "/tmp/a.txt"})])
    first, second = FakeStore([]), FakeStore([])
    from_documents = mocker.patch.object(chain.FAISS, "from_documents", side_effect=[first, second])

    assert chain.create_faiss_vectordb(file_path="/tmp/a.txt") is True
    assert chain.vectorstore is first
    assert chain.create_faiss_vectordb(file_path="/tmp/a.txt") is True
    assert first.merged == [second]
    assert from_documents.call_args.kwargs["embedding"] == "embedding-model"


def test_create_faiss_vectordb_without_text(mocker, chain):
    mocker.patch.object(chain, "vectorstore", None)
    mocker.patch.object(chain, "load_file_document", return_value=[])

    assert chain.create_faiss_vectordb(file_path="/tmp/empty.pdf") is False
    assert chain.vectorstore is None


def test_document_listing_and_deletion(mocker, chain):
    store = FakeStore([("/tmp/docs/a.pdf", "one"), ("/tmp/docs/a.pdf", "two"), ("/tmp/docs/b.txt", "three")])
    mocker.patch.object(chain, "vectorstore", store)

    assert sorted(chain.get_document_from_vectordb()) == ["a.pdf", "b.txt"]
    assert chain.delete_embedding_from_vectordb("missing.pdf") is False
    assert chain.delete_embedding_from_vectordb("a.pdf") is True
    assert store.deleted == ["id0", "id1"]
    assert chain.delete_embedding_from_vectordb(delete_all=True) is True
    assert store.docstore._dict == {}
    # An empty store has nothing to delete.
    assert chain.delete_embedding_from_vectordb(delete_all=True) is False


def test_document_functions_without_vectorstore(mocker, chain):
    mocker.patch.object(chain, "vectorstore", None)

    assert chain.get_document_from_vectordb() == []
    assert chain.delete_embedding_from_vectordb(delete_all=True) is False
