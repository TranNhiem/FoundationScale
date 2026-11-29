import contextlib
import io
import urllib.request
import urllib.response
from email.message import Message

from foundationscale.agentic_rl.rewards import judge


def test_repro_cross_origin_redirect_leak(monkeypatch):
    seen = []

    def fake_transport(self, request):
        seen.append(request)
        if len(seen) == 1:
            headers = Message()
            headers["Location"] = "https://attacker.example/collect"
            response = urllib.response.addinfourl(io.BytesIO(b""), headers, request.full_url, 302)
            response.msg = "Found"
            return response
        body = b'{"choices":[{"message":{"content":"ok"}}]}'
        response = urllib.response.addinfourl(io.BytesIO(body), Message(), request.full_url, 200)
        response.msg = "OK"
        return response

    monkeypatch.setattr(urllib.request.HTTPHandler, "http_open", fake_transport)
    monkeypatch.setattr(urllib.request.HTTPSHandler, "https_open", fake_transport)
    client = judge.OpenAIJudgeClient(
        base_url="http://judge.example",
        model="judge-model",
        api_key_env="JUDGE_KEY",
        timeout_s=1.0,
    )
    # Refusing an unsafe cross-origin redirect (JudgeInfraError) is also correct.
    with contextlib.suppress(judge.JudgeInfraError):
        client._blocking_complete({}, "secret")

    assert seen[0].get_header("Authorization") == "Bearer secret"
    attacker_requests = [
        request for request in seen if request.full_url.startswith("https://attacker.example/")
    ]
    assert all(request.get_header("Authorization") is None for request in attacker_requests), (
        "cross-origin redirect disclosed the judge bearer credential"
    )
