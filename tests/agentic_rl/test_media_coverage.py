"""Focused refusal and recomputation coverage for prompt-media evidence."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

import foundationscale.agentic_rl.harness.media_render as media_render
from foundationscale.agentic_rl import media
from foundationscale.agentic_rl.harness.media_render import MediaPromptRenderer, _input_ids
from foundationscale.agentic_rl.harness.native_tool_loop import _render
from foundationscale.agentic_rl.media_sidecar import (
    MEDIA_SIDECAR_KEY,
    MediaSidecarRefusal,
    PromptMediaSidecar,
    RecomputedModalityRow,
    attach_media_columns,
    build_prompt_sidecar,
    modality_key_kind,
    prompt_ids_digest,
    recompute_modality_kwargs,
    validate_text_row_declaration,
)
from foundationscale.rl.interfaces import ExperienceBatch

PLACEHOLDER = 77
PROMPT = [5, PLACEHOLDER, PLACEHOLDER, PLACEHOLDER, 6]
SEED = [{"role": "user", "content": "look"}]


def _bundle(tmp_path):
    source = tmp_path / "red.png"
    Image.new("RGB", (2, 1), (200, 0, 0)).save(source)
    return media.MediaBundle((media.cas_put(tmp_path, source, anchor_message_index=0, order=0),))


def _identity():
    return {
        "name_or_path": "org/model",
        "revision": "abc",
        "decode_policy": {"max_pixels": 1000, "mode": "RGB"},
        "placeholder_token_id": PLACEHOLDER,
        "processor_kwargs": {},
    }


def _raw(tmp_path):
    return build_prompt_sidecar(
        bundle=_bundle(tmp_path),
        identity=_identity(),
        seed_messages=SEED,
        tools_schema=(),
        prompt_ids=PROMPT,
    ).to_json()


def _processor(output):
    return SimpleNamespace(
        name_or_path="org/model",
        revision="abc",
        apply_chat_template=lambda *args, **kwargs: output,
    )


def _recompute(tmp_path, output, raw=None):
    sidecar = PromptMediaSidecar.from_json(raw or _raw(tmp_path))
    return recompute_modality_kwargs(sidecar, _processor(output), str(tmp_path), PROMPT)


def _traj(raw=None):
    return SimpleNamespace(metadata={MEDIA_SIDECAR_KEY: raw} if raw else {})


def test_modality_registry_and_text_declarations():
    assert modality_key_kind("pixel_values") == "image"
    assert modality_key_kind("mm_token_type_ids") == "token"
    assert modality_key_kind("custom_position_ids") == "token"
    with pytest.raises(MediaSidecarRefusal, match="audio/video"):
        modality_key_kind("input_features")
    with pytest.raises(MediaSidecarRefusal, match="ambiguous"):
        modality_key_kind("mystery")
    with pytest.raises(MediaSidecarRefusal, match="modality"):
        RecomputedModalityRow({}, modality="audio")
    with pytest.raises(MediaSidecarRefusal, match="adapter declared"):
        RecomputedModalityRow({"pixel_values": 1}, key_kinds={"pixel_values": "token"})
    row = RecomputedModalityRow({"pixel_values": 1})
    assert row.key_kinds["pixel_values"] == "image" and row.modality == "image"
    digest = prompt_ids_digest([1, 2])
    validate_text_row_declaration(modality="text", prompt_ids=[1, 2], recorded_sha256=digest)
    with pytest.raises(MediaSidecarRefusal, match="media_modality"):
        validate_text_row_declaration(modality="image", prompt_ids=[1, 2], recorded_sha256=digest)
    with pytest.raises(MediaSidecarRefusal, match="media_prompt_ids_sha256"):
        validate_text_row_declaration(modality="text", prompt_ids=[1, 2], recorded_sha256="0" * 64)


def test_sidecar_field_refusals(tmp_path):
    with pytest.raises(MediaSidecarRefusal, match="prompt_token_ids"):
        build_prompt_sidecar(
            bundle=_bundle(tmp_path),
            identity=_identity(),
            seed_messages=SEED,
            tools_schema=(),
            prompt_ids=[1, "2"],
        )
    cases = [
        (lambda r: r.update(modality="audio"), "modality"),
        (lambda r: r.update(bundle_json=[]), "bundle_json"),
        (lambda r: r.update(seed_messages=7), "seed_messages"),
        (lambda r: r.update(seed_messages=[{"role": "user"}]), "seed_messages"),
        (lambda r: r.update(seed_messages=[{"role": "user", "content": 3}]), "seed_messages"),
        (lambda r: r.update(tools_schema=[1]), "tools_schema"),
        (lambda r: r.update(prompt_ids_sha256="0"), "prompt_ids_sha256"),
        (lambda r: r.update(placeholder_spans=[]), "placeholder_spans"),
        (lambda r: r.update(placeholder_spans=[{"start": 1, "end": 4}]), "invalid keys"),
        (
            lambda r: r.update(placeholder_spans=[{"image_order": 0, "start": "1", "end": 4}]),
            "integers",
        ),
        (
            lambda r: r.update(placeholder_spans=[{"image_order": 1, "start": 1, "end": 4}]),
            "order or bounds",
        ),
        (lambda r: r["processor_identity"].update(name_or_path=""), "name_or_path"),
        (lambda r: r["processor_identity"].update(processor_kwargs=[]), "processor_kwargs"),
        (
            lambda r: r["processor_identity"].update(placeholder_token_id=True),
            "placeholder_token_id",
        ),
    ]
    for mutate, message in cases:
        raw = _raw(tmp_path)
        mutate(raw)
        with pytest.raises(MediaSidecarRefusal, match=message):
            PromptMediaSidecar.from_json(raw)


def test_sidecar_json_and_recompute_guards(tmp_path):
    raw = _raw(tmp_path)
    raw["tools_schema"] = [{"bad": {1, 2}}]
    with pytest.raises(MediaSidecarRefusal, match="sidecar JSON"):
        PromptMediaSidecar.from_json(raw)
    with pytest.raises(MediaSidecarRefusal, match="expected a JSON object"):
        PromptMediaSidecar.from_json([])
    raw = _raw(tmp_path)
    raw.pop("modality")
    with pytest.raises(MediaSidecarRefusal, match="missing keys"):
        PromptMediaSidecar.from_json(raw)
    sidecar = PromptMediaSidecar.from_json(_raw(tmp_path))
    with pytest.raises(MediaSidecarRefusal, match="prompt_media"):
        recompute_modality_kwargs(None, _processor({}), str(tmp_path), PROMPT)
    broken = object.__new__(PromptMediaSidecar)
    object.__setattr__(broken, "modality", "audio")
    with pytest.raises(MediaSidecarRefusal, match="modality"):
        recompute_modality_kwargs(broken, _processor({}), str(tmp_path), PROMPT)
    loaded = _processor({})
    loaded.name_or_path = "other/model"
    with pytest.raises(MediaSidecarRefusal, match="processor_identity.name_or_path"):
        recompute_modality_kwargs(sidecar, loaded, str(tmp_path), PROMPT)
    raw = _raw(tmp_path)
    raw["processor_identity"]["decode_policy"]["max_pixels"] = 1
    with pytest.raises(MediaSidecarRefusal, match="decode_policy.max_pixels"):
        _recompute(tmp_path, {}, raw)


def test_recompute_success_and_evidence_mismatches(tmp_path):
    output = {"input_ids": torch.tensor([PROMPT]), "pixel_values": torch.tensor([3])}
    row, count = _recompute(tmp_path, output)
    assert count == 1 and row["pixel_values"].item() == 3
    assert row.key_kinds["pixel_values"] == "image"
    with pytest.raises(MediaSidecarRefusal, match="media_processor"):
        _recompute(tmp_path, {})
    with pytest.raises(MediaSidecarRefusal, match="prompt_token_ids"):
        _recompute(tmp_path, {"input_ids": [5, PLACEHOLDER, 6]})
    raw = _raw(tmp_path)
    raw["prompt_ids_sha256"] = prompt_ids_digest([9])
    with pytest.raises(MediaSidecarRefusal, match="prompt_ids_sha256"):
        _recompute(tmp_path, {"input_ids": PROMPT}, raw)
    raw = _raw(tmp_path)
    raw["placeholder_spans"] = [{"image_order": 0, "start": 0, "end": 1}]
    with pytest.raises(MediaSidecarRefusal, match="placeholder_spans"):
        _recompute(tmp_path, {"input_ids": PROMPT}, raw)


def test_attach_columns_refuses_misaligned_or_misdescribed_rows(tmp_path):
    raw = json.dumps(_raw(tmp_path))
    batch = ExperienceBatch(
        columns={"prompt_token_ids": ((1, 2), tuple(PROMPT))}, required=("prompt_token_ids",)
    )
    with pytest.raises(MediaSidecarRefusal, match="trajectories"):
        attach_media_columns(batch, [_traj(raw)])
    one = ExperienceBatch(columns={"prompt_token_ids": ((1, 2),)}, required=("prompt_token_ids",))
    with pytest.raises(MediaSidecarRefusal, match="row 0"):
        attach_media_columns(one, [_traj(raw)])
    good = ExperienceBatch(
        columns={"prompt_token_ids": (tuple(PROMPT),)}, required=("prompt_token_ids",)
    )
    out = attach_media_columns(good, [_traj(raw)])
    assert out.columns["media_modality"] == ("image",)
    assert isinstance(out.columns["media_sidecar"][0], PromptMediaSidecar)


def test_input_ids_normalization_and_refusals():
    assert _input_ids({"input_ids": torch.tensor([[4, 5]])}) == [4, 5]
    with pytest.raises(media.MediaRefusal, match="processor.*no input_ids"):
        _input_ids({})
    with pytest.raises(media.MediaRefusal, match="non-integer input_ids"):
        _input_ids([1, "2"])


def test_renderer_prepare_and_render_refusals(tmp_path):
    bundle = _bundle(tmp_path)
    with pytest.raises(media.MediaRefusal, match="max_pixels"):
        MediaPromptRenderer(SimpleNamespace(), tmp_path, max_pixels=0)
    with pytest.raises(media.MediaRefusal, match="max_pixels=1"):
        MediaPromptRenderer(SimpleNamespace(), tmp_path, max_pixels=1).prepare(SEED, bundle)
    renderer = MediaPromptRenderer(SimpleNamespace(), tmp_path)
    with pytest.raises(media.MediaRefusal, match="prepare"):
        renderer.render(SEED, (), add_generation_prompt=False)
    prepared = renderer.prepare(SEED, bundle)
    with pytest.raises(media.MediaRefusal, match="content is not a str"):
        prepared.render([{"role": "user", "content": None}], (), add_generation_prompt=False)
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"\x89PNG\r\n\x1a\n" + b"corrupt" * 8)  # passes the CAS sniff, fails decode
    ref = media.cas_put(tmp_path, bad, anchor_message_index=0, order=0)
    with pytest.raises(media.MediaRefusal, match="cas_uri"):
        renderer.prepare(SEED, media.MediaBundle((ref,)))


def test_lazy_generation_proxy(monkeypatch):
    from foundationscale.agentic_rl.engines import chat_media

    async def fake(*args, **kwargs):
        return args, kwargs

    monkeypatch.setattr(chat_media, "generate_chat_media", fake)
    coroutine = media_render.generate_chat_media("client", marker=3)
    with pytest.raises(StopIteration) as stopped:
        coroutine.send(None)
    assert stopped.value.value == (("client",), {"marker": 3})


def test_native_render_delegates_to_media_renderer():
    seen = {}

    def render(messages, tools, *, add_generation_prompt):
        seen.update(messages=messages, tools=tools, generation=add_generation_prompt)
        return [8]

    tools = ({"name": "tool"},)
    assert _render(
        None, SEED, tools, add_generation_prompt=True, media_renderer=SimpleNamespace(render=render)
    ) == [8]
    assert seen == {"messages": SEED, "tools": tools, "generation": True}


# native_tool_loop.py:620-626, 637 and 1003-1014 require a full media episode/engine;
# those long-episode branches are intentionally left to the episode integration tests.
