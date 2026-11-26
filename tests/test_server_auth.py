import pytest

pytest.importorskip("fastapi")

from fastapi import FastAPI
from fastapi.testclient import TestClient

import llama_cpp
from llama_cpp.server.app import get_llama_proxy, get_server_settings, router
from llama_cpp.server.settings import ServerSettings


MODEL = "./vendor/llama.cpp/models/ggml-vocab-llama-spm.gguf"


def make_client(api_key):
    llama = llama_cpp.Llama(model_path=MODEL, vocab_only=True, verbose=False)

    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_llama_proxy] = lambda: lambda model=None: llama
    app.dependency_overrides[get_server_settings] = lambda: ServerSettings(
        api_key=api_key
    )
    return TestClient(app)


def tokenize(client, headers=None):
    return client.post(
        "/extras/tokenize", json={"input": "Hello World"}, headers=headers or {}
    )


def test_api_key_not_required_when_unset():
    assert tokenize(make_client(None)).status_code == 200


def test_api_key_accepts_matching_bearer_token():
    client = make_client("secret-key")
    headers = {"Authorization": "Bearer secret-key"}

    assert tokenize(client, headers).status_code == 200


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Authorization": "Bearer wrong-key"},
        {"Authorization": "Bearer secret-key-but-longer"},
        # Non-ASCII header bytes must be rejected, not raise a TypeError.
        {"Authorization": b"Bearer d\xe9j\xe0"},
    ],
)
def test_api_key_rejects_missing_or_wrong_bearer_token(headers):
    response = tokenize(make_client("secret-key"), headers)

    assert response.status_code == 401
