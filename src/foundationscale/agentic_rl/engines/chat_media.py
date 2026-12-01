"""MM-1b: one checked multimodal generation through vLLM chat completions.

vLLM 0.21 completions with ``multi_modal_data`` ignores images and is therefore
not used. Chat completions with OpenAI ``image_url`` parts returns top-level
``prompt_token_ids`` matching the HF processor ids; any absence or disagreement
is a refusal, so a server-side re-templating can never become training data.
"""

from __future__ import annotations

import asyncio
import base64
import os
from collections.abc import Mapping, Sequence
from typing import Any

from foundationscale.agentic_rl import media
from foundationscale.agentic_rl.engines import EngineRefusal
from foundationscale.agentic_rl.engines.vllm import (
    VLLMClient,
    _completions_payload,
    _parse_completions_response,
    _request,
)
from foundationscale.agentic_rl.harness.base import Generation, SamplingParams

__all__ = ("PromptTokenIdsRefusal", "generate_chat_media")


class PromptTokenIdsRefusal(EngineRefusal):
    """The server did not prove that it consumed the trainer's exact prompt ids."""


def _openai_messages(
    messages: Sequence[Mapping[str, str]],
    bundle: media.MediaBundle,
    cas_root: str | os.PathLike[str],
) -> list[dict[str, Any]]:
    bundle.validate_anchors(messages)
    anchored: dict[int, list[media.ImageRef]] = {}
    for ref in bundle.images:
        anchored.setdefault(ref.anchor_message_index, []).append(ref)
    rendered: list[dict[str, Any]] = []
    for index, message in enumerate(messages):
        text = message.get("content")
        if not isinstance(text, str):
            raise EngineRefusal(
                f"generate_chat_media: message {index} content is {text!r}, not a str"
            )
        parts: list[dict[str, Any]] = [{"type": "text", "text": text}]
        for ref in anchored.get(index, ()):
            image_bytes = media.verify_image(cas_root, ref)
            encoded = base64.b64encode(image_bytes).decode("ascii")
            parts.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{ref.mime};base64,{encoded}"},
                }
            )
        rendered.append({"role": message.get("role"), "content": parts})
    return rendered


def _check_prompt_ids(response: Mapping[str, Any], expected: Sequence[int], *, origin: str) -> None:
    actual = response.get("prompt_token_ids")
    if actual is None:
        raise PromptTokenIdsRefusal(
            f"{origin}: top-level 'prompt_token_ids' is absent; refusing to train on "
            "a prompt whose tokenization the server did not report"
        )
    if not isinstance(actual, list) or not all(type(token) is int for token in actual):
        raise PromptTokenIdsRefusal(
            f"{origin}: top-level 'prompt_token_ids' is {actual!r}, not a list[int]"
        )
    expected_ids = list(expected)
    if actual != expected_ids:
        raise PromptTokenIdsRefusal(
            f"{origin}: prompt_token_ids mismatch: server returned {actual!r}, trainer "
            f"expected {expected_ids!r}; refusing to train on a re-templated prompt"
        )


def _chat_logprobs(choice: Mapping[str, Any], *, origin: str) -> dict[str, Any]:
    """Chat ``logprobs.content[i]`` -> completions ``token_logprobs`` (measured vLLM 0.21 shape).

    Each entry names its token as ``token_id:<n>`` (``return_tokens_as_token_ids``); that id
    must equal ``choice.token_ids`` at the same position, so a logprob can never be paired
    with the wrong sampled token.
    """
    field = choice.get("logprobs")
    content = field.get("content") if isinstance(field, dict) else None
    token_ids = choice.get("token_ids")
    if not isinstance(content, list) or not isinstance(token_ids, list):
        return {"token_logprobs": None}  # the shared parser names the missing field
    if len(content) != len(token_ids):
        raise PromptTokenIdsRefusal(
            f"{origin}: chat logprobs.content has {len(content)} entries for "
            f"{len(token_ids)} sampled token id(s)"
        )
    values: list[Any] = []
    for position, (entry, token_id) in enumerate(zip(content, token_ids, strict=True)):
        named = entry.get("token") if isinstance(entry, dict) else None
        if named != f"token_id:{token_id}":
            raise PromptTokenIdsRefusal(
                f"{origin}: chat logprobs.content[{position}].token is {named!r}, expected "
                f"'token_id:{token_id}' (logprob/token misalignment)"
            )
        values.append(entry.get("logprob"))
    return {"token_logprobs": values}


def _parse_chat_response(response: Mapping[str, Any], *, origin: str) -> Generation:
    """Adapt a chat response (message.content, logprobs.content) to the completions parser."""
    choices = response.get("choices")
    choice = choices[0] if isinstance(choices, list) and choices else None
    shaped = dict(response)
    if isinstance(choice, dict):
        message = choice.get("message")
        text = message.get("content") if isinstance(message, dict) else None
        shaped["choices"] = [
            {**choice, "text": text, "logprobs": _chat_logprobs(choice, origin=origin)}
        ]
    return _parse_completions_response(shaped, origin=origin)


async def generate_chat_media(
    client: VLLMClient,
    messages: Sequence[Mapping[str, str]],
    bundle: media.MediaBundle,
    cas_root: str | os.PathLike[str],
    expected_prompt_ids: Sequence[int],
    sampling: SamplingParams,
    tools: Sequence[Mapping[str, Any]] = (),
) -> Generation:
    """Send exactly one ``POST /v1/chat/completions`` and return a ``Generation``.

    Text seed messages become OpenAI content parts; each bundle image is verified
    through the media CAS and appended to its anchored user message in bundle order.
    HTTP and response-shape failures retain ``VLLMClient``'s error conventions.
    """
    payload = _completions_payload(client.served_model_name, (), sampling)
    payload.pop("prompt")
    payload["messages"] = _openai_messages(messages, bundle, cas_root)
    if tools:
        # The trainer re-renders the prompt WITH the tool declarations; the server must render
        # the same prompt or prompt_token_ids cannot match (GPU smoke 2026-12-01: 108 tokens
        # missing). tool_choice none: the harness parses tool calls itself (inline protocol).
        payload["tools"] = [dict(tool) for tool in tools]
        payload["tool_choice"] = "none"
    url = client._url("v1/chat/completions")
    response = await asyncio.to_thread(_request, url, payload, timeout_s=client.timeout_s)
    _check_prompt_ids(response, expected_prompt_ids, origin=url)
    return _parse_chat_response(response, origin=url)
