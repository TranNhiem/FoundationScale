from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from PIL import Image

import foundationscale.agentic_rl.harness.media_render as media_render
from foundationscale.agentic_rl import media
from foundationscale.agentic_rl.harness.base import EpisodeBudget, EpisodeTask, SamplingParams
from foundationscale.agentic_rl.harness.media_render import (
    MediaGenerationClient,
    MediaPromptRenderer,
)
from foundationscale.agentic_rl.harness.native_tool_loop import (
    CompactionPolicy,
    NativeToolLoop,
    NativeToolLoopRefusal,
)


def _put_image(root, color, order, anchor=0):
    source = root / f"source-{anchor}-{order}.png"
    Image.new("RGB", (2, 1), color).save(source)
    return media.cas_put(root, source, anchor_message_index=anchor, order=order)


class FakeProcessor:
    def __init__(self, image_tokens=3):
        self.image_tokens = image_tokens
        self.calls = []

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        ids = []
        for message in messages:
            for part in message["content"]:
                if part["type"] == "text":
                    ids.append(10 + len(part["text"]))
                else:
                    marker = part["image"].getpixel((0, 0))[0]
                    ids.extend([1000 + marker] * self.image_tokens)
        if kwargs["add_generation_prompt"]:
            ids.append(999)
        return {"input_ids": ids}


def test_processor_expands_images_in_text_then_bundle_order(tmp_path):
    first = _put_image(tmp_path, (10, 0, 0), 0)
    second = _put_image(tmp_path, (20, 0, 0), 1)
    bundle = media.MediaBundle((first, second))
    processor = FakeProcessor(image_tokens=3)
    renderer = MediaPromptRenderer(processor, tmp_path).prepare(
        [{"role": "user", "content": "look"}], bundle
    )

    ids = renderer.render([{"role": "user", "content": "look"}], (), add_generation_prompt=False)

    assert ids == [14] + [1010] * 3 + [1020] * 3
    parts = processor.calls[0][0][0]["content"]
    assert [part["type"] for part in parts] == ["text", "image", "image"]
    assert [part["image"].getpixel((0, 0)) for part in parts[1:]] == [
        (10, 0, 0),
        (20, 0, 0),
    ]
    assert processor.calls[0][1]["tools"] is None


def test_prepare_refuses_corrupted_cas_bytes(tmp_path):
    ref = _put_image(tmp_path, (10, 0, 0), 0)
    path = media.cas_path(tmp_path, ref)
    corrupted = bytearray(path.read_bytes())
    corrupted[-1] ^= 1
    path.write_bytes(corrupted)
    renderer = MediaPromptRenderer(FakeProcessor(), tmp_path)

    with pytest.raises(media.MediaRefusal, match="sha256"):
        renderer.prepare([{"role": "user", "content": "look"}], media.MediaBundle((ref,)))


def test_adapter_passes_live_messages_and_exact_expected_ids(tmp_path, monkeypatch):
    bundle = media.MediaBundle((_put_image(tmp_path, (10, 0, 0), 0),))
    messages = [{"role": "user", "content": "look"}]
    client = object()
    sentinel = object()
    seen = {}

    async def fake_generate(*args, **kwargs):
        seen["args"] = args
        seen["kwargs"] = kwargs
        return sentinel

    monkeypatch.setattr(media_render, "generate_chat_media", fake_generate)
    adapter = MediaGenerationClient(client, messages, bundle, tmp_path)
    sampling = SamplingParams(
        temperature=1.0,
        top_p=1.0,
        top_k=0,
        min_p=0.0,
        presence_penalty=0.0,
        repetition_penalty=1.0,
        max_new_tokens=5,
    )
    result = asyncio.run(adapter.generate((4, 8, 15), sampling))

    assert result is sentinel
    assert seen["args"] == (client, messages, bundle, tmp_path)
    assert seen["args"][1] is messages
    assert seen["kwargs"] == {"expected_prompt_ids": (4, 8, 15), "sampling": sampling, "tools": ()}


class _Spec:
    def to_openai(self):
        return {}


class Gemma4Parser:
    name = "gemma4"

    def parse(self, text):
        return [], text


class TextParser(Gemma4Parser):
    name = "text"


def _loop(**kwargs):
    return NativeToolLoop(
        tools={"bash": _Spec()},
        parser=kwargs.pop("parser", Gemma4Parser()),
        tokenizer=object(),
        sampling=SamplingParams(
            temperature=1.0,
            top_p=1.0,
            top_k=0,
            min_p=0.0,
            presence_penalty=0.0,
            repetition_penalty=1.0,
            max_new_tokens=4,
        ),
        media_renderer=object(),
        **kwargs,
    )


def _run_refusal(loop, bundle, **kwargs):
    task = EpisodeTask(
        uid="media-task",
        session_id="media-task#0",
        messages=({"role": "user", "content": "look"},),
        prompt_media=bundle,
    )
    budget = EpisodeBudget(step_limit=1, max_response_tokens=8, max_observation_chars=100)
    env = SimpleNamespace(episode_timeout_s=100)
    return asyncio.run(loop.run_episode(task, client=object(), env=env, budget=budget, **kwargs))


def test_media_loop_configuration_refusals(tmp_path):
    bundle = media.MediaBundle((_put_image(tmp_path, (10, 0, 0), 0),))

    with pytest.raises(NativeToolLoopRefusal, match="'compaction'"):
        _run_refusal(_loop(compaction=CompactionPolicy(mode="external", trigger_tokens=1)), bundle)
    with pytest.raises(NativeToolLoopRefusal, match="'checkpoint_hook'"):
        _run_refusal(_loop(), bundle, checkpoint_hook=object())
    with pytest.raises(NativeToolLoopRefusal, match="'resume'"):
        _run_refusal(_loop(), bundle, resume=object())
    with pytest.raises(NativeToolLoopRefusal, match="'parser'"):
        _run_refusal(_loop(parser=TextParser()), bundle)
