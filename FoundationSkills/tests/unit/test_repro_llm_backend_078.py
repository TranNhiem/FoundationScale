import json

from foundationskills.skills.data_engine import llm_backend


def test_repro_cache_entry_validation(tmp_path):
    class FakeBackend:
        kind = "fake"
        model = "test-model"

        def __init__(self):
            self.calls = 0
            self.live = llm_backend.LLMResponse(
                content="live",
                finish_reason="stop",
                prompt_tokens=2,
                completion_tokens=3,
                cache_hit=False,
                error=None,
            )

        def complete(self, messages, **kwargs):
            self.calls += 1
            return self.live

    messages = [{"role": "user", "content": "hello"}]
    for index, malformed in enumerate(({}, {"error": "http 500"})):
        inner = FakeBackend()
        cached = llm_backend.CachedBackend(inner, str(tmp_path / str(index)))
        key = cached._key(
            messages,
            temperature=0.0,
            max_tokens=1024,
            seed=0,
            json_mode=False,
        )
        assert key is not None
        path = cached._path(key)
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(malformed), encoding="utf-8")

        response = cached.complete(messages)

        assert response == inner.live
        assert inner.calls == 1
