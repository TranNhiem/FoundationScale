"""MM-1b: one full media episode records a prompt sidecar that matches the scored prompt."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
from pathlib import Path

from PIL import Image

import foundationscale.agentic_rl.harness.media_render as media_render
from foundationscale.agentic_rl import media
from foundationscale.agentic_rl.harness.gemma4_protocol import Gemma4InlineObservations
from foundationscale.agentic_rl.harness.media_render import MediaPromptRenderer
from foundationscale.agentic_rl.media_sidecar import (
    MEDIA_SIDECAR_KEY,
    PromptMediaSidecar,
    prompt_ids_digest,
)

_SPEC = importlib.util.spec_from_file_location(
    "_mm1b_native_tool_loop_helpers", Path(__file__).with_name("test_native_tool_loop.py")
)
assert _SPEC is not None and _SPEC.loader is not None
_H = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _H
_SPEC.loader.exec_module(_H)

MARKER = 10
IMAGE_TOKEN = 1000 + MARKER


class _Processor:
    """Chat-template stand-in: text part -> one id, image -> 3 placeholder ids."""

    name_or_path = "org/model"
    revision = "rev1"
    image_token_id = IMAGE_TOKEN

    def apply_chat_template(self, messages, **kwargs):
        ids = []
        for message in messages:
            for part in message["content"]:
                if part["type"] == "text":
                    ids.append(10 + len(part["text"]))
                else:
                    ids.extend([1000 + part["image"].getpixel((0, 0))[0]] * 3)
        if kwargs.get("add_generation_prompt"):
            ids.append(999)
        return {"input_ids": ids}


def test_media_episode_writes_a_sidecar_for_the_scored_prompt(tmp_path, monkeypatch):
    source = tmp_path / "red.png"
    Image.new("RGB", (2, 1), (MARKER, 0, 0)).save(source)
    bundle = media.MediaBundle((media.cas_put(tmp_path, source, anchor_message_index=0, order=0),))

    async def fake_chat(*args, **kwargs):
        return _H._generation("Final answer: 3")

    monkeypatch.setattr(media_render, "generate_chat_media", fake_chat)
    parser = _H._loop().parser

    class _Gemma4Named(type(parser)):  # type: ignore[misc]
        name = "gemma4"

    loop = _H._loop(
        parser=_Gemma4Named(),
        media_renderer=MediaPromptRenderer(_Processor(), tmp_path),
        inline_observations=Gemma4InlineObservations(
            encode_plain=lambda text: [800_000 + ord(ch) for ch in text],
            open_id=900_001,
            close_id=900_002,
            string_id=900_003,
        ),
    )
    task = _H._task(messages=({"role": "user", "content": "how many bars?"},), prompt_media=bundle)
    outcome = asyncio.run(
        loop.run_episode(task, client=object(), env=_H.FakeEnvironment(), budget=_H._budget())
    )
    raw = outcome.metadata[MEDIA_SIDECAR_KEY]
    sidecar = PromptMediaSidecar.from_json(json.loads(raw))
    prompt_ids = [tok for turn in outcome.prompt_turns for tok in turn.token_ids]
    assert sidecar.prompt_ids_sha256 == prompt_ids_digest(prompt_ids)
    assert IMAGE_TOKEN in prompt_ids
    assert [dict(span) for span in sidecar.placeholder_spans][0]["end"] - [
        dict(span) for span in sidecar.placeholder_spans
    ][0]["start"] == 3
    assert sidecar.seed_messages[0]["content"] == "how many bars?"


def test_media_episode_refuses_without_inline_observations(tmp_path):
    import pytest

    from foundationscale.agentic_rl.harness.native_tool_loop import NativeToolLoopRefusal

    source = tmp_path / "red.png"
    Image.new("RGB", (2, 1), (MARKER, 0, 0)).save(source)
    bundle = media.MediaBundle((media.cas_put(tmp_path, source, anchor_message_index=0, order=0),))
    parser = _H._loop().parser

    class _Gemma4Named(type(parser)):  # type: ignore[misc]
        name = "gemma4"

    loop = _H._loop(
        parser=_Gemma4Named(), media_renderer=MediaPromptRenderer(_Processor(), tmp_path)
    )
    task = _H._task(messages=({"role": "user", "content": "q"},), prompt_media=bundle)
    with pytest.raises(NativeToolLoopRefusal, match="inline_observations"):
        asyncio.run(
            loop.run_episode(task, client=object(), env=_H.FakeEnvironment(), budget=_H._budget())
        )
