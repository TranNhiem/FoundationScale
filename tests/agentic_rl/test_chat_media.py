"""MM-1b chat-route generation (engines.chat_media) against the measured vLLM 0.21 shape."""

from __future__ import annotations

import asyncio
import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

from foundationscale.agentic_rl.engines import EngineInfraError, chat_media
from foundationscale.agentic_rl.engines.vllm import VLLMClient
from foundationscale.agentic_rl.harness.base import SamplingParams
from foundationscale.agentic_rl.media import MediaBundle, MediaRefusal, cas_path, cas_put

_SPEC = importlib.util.spec_from_file_location(
    "_cm_media_helpers", Path(__file__).with_name("test_media_contract.py")
)
assert _SPEC is not None and _SPEC.loader is not None
_M = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _M
_SPEC.loader.exec_module(_M)

PROMPT = [2, 105, 9999, 106]
MESSAGES = ({"role": "system", "content": "sys"}, {"role": "user", "content": "colour?"})
SAMPLING = SamplingParams(
    temperature=1.0, top_p=1.0, top_k=0, min_p=0.0, presence_penalty=0.0,
    repetition_penalty=1.0, max_new_tokens=8,
)  # fmt: skip


def _response(**over: Any) -> dict[str, Any]:
    """The measured shape: choice.token_ids + logprobs.content[i] {token: 'token_id:<n>'}."""
    choice = {
        "index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Blue"},
        "token_ids": [16520, 106],
        "logprobs": {"content": [
            {"token": "token_id:16520", "logprob": -0.25, "top_logprobs": []},
            {"token": "token_id:106", "logprob": -0.5, "top_logprobs": []},
        ]},
    }  # fmt: skip
    choice.update(over.pop("choice", {}))
    return {"choices": [choice], "prompt_token_ids": list(PROMPT), **over}


def _run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, response: Any) -> tuple[Any, list]:
    calls: list = []

    def fake(url: str, body: Any, *, timeout_s: float, expect_json: bool = True) -> Any:
        calls.append((url, body))
        if isinstance(response, Exception):
            raise response
        return response

    monkeypatch.setattr(chat_media, "_request", fake)
    root = tmp_path / "cas"
    ref = cas_put(root, _M._png(tmp_path / "a.png"), anchor_message_index=1, order=0)
    client = VLLMClient(base_url="http://127.0.0.1:1", timeout_s=5.0, served_model_name="policy")
    gen = asyncio.run(
        chat_media.generate_chat_media(
            client, MESSAGES, MediaBundle(images=(ref,)), root, PROMPT, SAMPLING
        )
    )
    return gen, calls


def test_match_returns_the_generation_and_sends_openai_parts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gen, calls = _run(tmp_path, monkeypatch, _response())
    assert gen.token_ids == (16520, 106) and gen.logprobs == (-0.25, -0.5)
    url, body = calls[0]
    assert url.endswith("/v1/chat/completions") and "prompt" not in body
    parts = body["messages"][1]["content"]
    assert [p["type"] for p in parts] == ["text", "image_url"]
    assert parts[1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert body["messages"][0]["content"] == [{"type": "text", "text": "sys"}]


@pytest.mark.parametrize(
    ("over", "match"),
    [
        ({"prompt_token_ids": [2, 105]}, "mismatch"),
        ({"prompt_token_ids": None}, "absent"),
        ({"prompt_token_ids": [2, "105"]}, "not a list"),
        ({"choice": {"token_ids": [16520]}}, "1 sampled token"),
        ({"choice": {"token_ids": [16520, 107]}}, "misalignment"),
    ],
)
def test_untrustworthy_responses_are_named_refusals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, over: dict, match: str
) -> None:
    with pytest.raises(chat_media.PromptTokenIdsRefusal, match=match):
        _run(tmp_path, monkeypatch, _response(**over))


def test_missing_logprobs_and_http_errors_keep_the_client_conventions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(EngineInfraError, match="token_logprobs"):
        _run(tmp_path, monkeypatch, _response(choice={"logprobs": None}))
    with pytest.raises(EngineInfraError, match="down"):
        _run(tmp_path, monkeypatch, EngineInfraError("transport", "server down"))


def test_bad_inputs_are_refused_before_any_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "cas"
    ref = cas_put(root, _M._png(tmp_path / "a.png"), anchor_message_index=1, order=0)
    client = VLLMClient(base_url="http://127.0.0.1:1", timeout_s=5.0, served_model_name="policy")
    monkeypatch.setattr(chat_media, "_request", lambda *a, **k: pytest.fail("no request"))
    bad = ({"role": "system", "content": "sys"}, {"role": "user", "content": None})
    with pytest.raises(chat_media.EngineRefusal, match="not a str"):
        asyncio.run(
            chat_media.generate_chat_media(
                client,
                bad,
                MediaBundle(images=(ref,)),
                root,
                PROMPT,
                SAMPLING,  # type: ignore[arg-type]
            )
        )
    cas_path(root, ref).write_bytes(b"tampered")
    with pytest.raises(MediaRefusal):
        asyncio.run(
            chat_media.generate_chat_media(
                client, MESSAGES, MediaBundle(images=(ref,)), root, PROMPT, SAMPLING
            )
        )


def test_tools_are_sent_so_the_server_renders_the_same_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list = []

    def fake(url: str, body: Any, *, timeout_s: float, expect_json: bool = True) -> Any:
        calls.append(body)
        return _response()

    monkeypatch.setattr(chat_media, "_request", fake)
    root = tmp_path / "cas"
    ref = cas_put(root, _M._png(tmp_path / "a.png"), anchor_message_index=1, order=0)
    client = VLLMClient(base_url="http://127.0.0.1:1", timeout_s=5.0, served_model_name="policy")
    tools = ({"type": "function", "function": {"name": "bash", "parameters": {}}},)
    asyncio.run(
        chat_media.generate_chat_media(
            client, MESSAGES, MediaBundle(images=(ref,)), root, PROMPT, SAMPLING, tools=tools
        )
    )
    assert calls[0]["tools"] == [dict(tools[0])]
    assert calls[0]["tool_choice"] == "none"
    asyncio.run(
        chat_media.generate_chat_media(
            client, MESSAGES, MediaBundle(images=(ref,)), root, PROMPT, SAMPLING
        )
    )
    assert "tools" not in calls[1]
