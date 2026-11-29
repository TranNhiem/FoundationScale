from foundationskills.skills.data_engine.llm_backend import (
    CachedBackend,
    OpenAICompatibleBackend,
)


def test_repro_invalid_utf8_not_accepted_or_cached(tmp_path):
    payload = b'{"choices":[{"message":{"content":"ok\xff"},"finish_reason":"stop"}]}'

    class FakeResponse:
        def read(self):
            return payload

        def close(self):
            pass

    backend = OpenAICompatibleBackend(
        {
            "kind": "openai_compatible",
            "base_url": "http://localhost:8000",
            "model": "test-model",
            "max_retries": 0,
        }
    )
    backend.opener = lambda request, timeout: FakeResponse()
    cached = CachedBackend(backend, str(tmp_path))

    response = cached.complete([{"role": "user", "content": "hello"}])

    assert response.error is not None
    assert response.content is None
    assert list(tmp_path.rglob("*.json")) == []
