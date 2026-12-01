"""MM-1b 2c: the producer side -- episode sidecar -> optional media batch columns."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image

from foundationscale.agentic_rl import media
from foundationscale.agentic_rl.media_sidecar import (
    MEDIA_SIDECAR_KEY,
    MediaSidecarRefusal,
    PromptMediaSidecar,
    attach_media_columns,
    build_prompt_sidecar,
    placeholder_token_id,
    processor_identity,
    prompt_ids_digest,
)
from foundationscale.rl.interfaces import ExperienceBatch

PLACEHOLDER = 77
SEED = [{"role": "user", "content": "what is in the image?"}]


def _bundle(tmp_path):
    source = tmp_path / "red.png"
    Image.new("RGB", (2, 1), (200, 0, 0)).save(source)
    return media.MediaBundle((media.cas_put(tmp_path, source, anchor_message_index=0, order=0),))


def _identity():
    processor = SimpleNamespace(
        name_or_path="org/model", revision="abc", image_token_id=PLACEHOLDER
    )
    return processor_identity(
        processor, processor_kwargs={"do_pan_and_scan": False}, max_pixels=1000
    )


def _sidecar(tmp_path, prompt):
    return build_prompt_sidecar(
        bundle=_bundle(tmp_path),
        identity=_identity(),
        seed_messages=SEED,
        tools_schema=(),
        prompt_ids=prompt,
    )


def _traj(raw=None):
    return SimpleNamespace(metadata={MEDIA_SIDECAR_KEY: raw} if raw else {})


def test_placeholder_token_id_sources_and_refusal():
    assert placeholder_token_id(SimpleNamespace(image_token_id=5)) == 5
    tok = SimpleNamespace(convert_tokens_to_ids=lambda t: 9 if t == "<img>" else -1)
    assert placeholder_token_id(SimpleNamespace(image_token="<img>", tokenizer=tok)) == 9
    with pytest.raises(MediaSidecarRefusal, match="placeholder_token_id"):
        placeholder_token_id(SimpleNamespace())


def test_processor_identity_records_reload_keys_and_refuses_nameless():
    identity = _identity()
    assert identity["name_or_path"] == "org/model" and identity["revision"] == "abc"
    assert identity["placeholder_token_id"] == PLACEHOLDER
    assert identity["decode_policy"] == {"max_pixels": 1000, "mode": "RGB"}
    with pytest.raises(MediaSidecarRefusal, match="name_or_path"):
        processor_identity(SimpleNamespace(image_token_id=1), processor_kwargs={}, max_pixels=1)


def test_sidecar_spans_digest_and_json_roundtrip(tmp_path):
    prompt = [5, PLACEHOLDER, PLACEHOLDER, PLACEHOLDER, 6]
    sidecar = _sidecar(tmp_path, prompt)
    assert sidecar.prompt_ids_sha256 == prompt_ids_digest(prompt)
    assert [dict(span) for span in sidecar.placeholder_spans] == [
        {"image_order": 0, "start": 1, "end": 4}
    ]
    again = PromptMediaSidecar.from_json(json.loads(json.dumps(sidecar.to_json())))
    assert again.to_json() == sidecar.to_json()


def test_text_only_batch_is_returned_unchanged():
    batch = ExperienceBatch(
        columns={"prompt_token_ids": ((1, 2), (3,))}, required=("prompt_token_ids",)
    )
    assert attach_media_columns(batch, [_traj(), _traj()]) is batch


def test_mixed_batch_declares_every_row(tmp_path):
    media_prompt = (5, PLACEHOLDER, PLACEHOLDER, PLACEHOLDER, 6)
    raw = json.dumps(_sidecar(tmp_path, media_prompt).to_json())
    batch = ExperienceBatch(
        columns={"prompt_token_ids": ((1, 2), media_prompt)}, required=("prompt_token_ids",)
    )
    out = attach_media_columns(batch, [_traj(), _traj(raw)])
    assert out.columns["media_modality"] == ("text", "image")
    assert out.columns["media_sidecar"][0] is None
    assert isinstance(out.columns["media_sidecar"][1], PromptMediaSidecar)
    assert out.columns["media_prompt_ids_sha256"][0] == prompt_ids_digest((1, 2))
    assert out.columns["prompt_token_ids"] == batch.columns["prompt_token_ids"]


def test_sidecar_for_a_different_prompt_is_refused(tmp_path):
    raw = json.dumps(_sidecar(tmp_path, [5, PLACEHOLDER, 6]).to_json())
    batch = ExperienceBatch(
        columns={"prompt_token_ids": ((5, PLACEHOLDER, 7),)}, required=("prompt_token_ids",)
    )
    with pytest.raises(MediaSidecarRefusal, match="digest"):
        attach_media_columns(batch, [_traj(raw)])


def test_row_count_mismatch_is_refused(tmp_path):
    raw = json.dumps(_sidecar(tmp_path, [5, PLACEHOLDER, 6]).to_json())
    batch = ExperienceBatch(
        columns={"prompt_token_ids": ((5, PLACEHOLDER, 6),)}, required=("prompt_token_ids",)
    )
    with pytest.raises(MediaSidecarRefusal, match="trajectories"):
        attach_media_columns(batch, [_traj(raw), _traj()])


def test_unregistered_image_token_resolving_to_unk_is_refused():
    tok = SimpleNamespace(convert_tokens_to_ids=lambda t: 0, unk_token_id=0)
    with pytest.raises(MediaSidecarRefusal, match="placeholder_token_id"):
        placeholder_token_id(SimpleNamespace(image_token="<image>", tokenizer=tok))


# --- MM-1b smoke blocker: the real-run CLI must wire the harness media renderer --------------


def _cli_config(tmp_path: Any, parser: str, cas_root: str | None) -> Any:
    import json as _json

    from foundationscale.agentic_rl.config import build_config

    tasks = tmp_path / "tasks.jsonl"
    tasks.write_text(
        _json.dumps({"uid": "t1", "messages": [{"role": "user", "content": "x"}]}) + "\n"
    )
    trainer: dict[str, Any] = {"max_steps": 1}
    if cas_root is not None:
        trainer["media_cas_root"] = cas_root
    raw = {
        "policy": {"model_path": "some/vlm"},
        "trainer": trainer,
        "engine": {
            "kind": "vllm",
            "command": ["python3", "-m", "vllm.entrypoints.openai.api_server", "--port", "8000"],
            "port": 8000,
            "served_model_name": "some/vlm",
            "log_dir": str(tmp_path),
            "reload_mode": "collective_rpc",
        },
        "env": {"backend": "local", "allow_unsandboxed": True},
        "harness": {"parser": parser},
        "budget": {"step_limit": 2, "max_response_tokens": 64, "max_observation_chars": 128},
        "sampling": {
            "temperature": 1.0,
            "top_p": 1.0,
            "top_k": 0,
            "min_p": 0.0,
            "presence_penalty": 0.0,
            "repetition_penalty": 1.0,
            "max_new_tokens": 16,
        },
        "rollout": {
            "tasks_path": str(tasks),
            "tasks_per_step": 1,
            "group_size": 2,
            "max_concurrency": 2,
        },
        "reward": {"abc2midi_bin": "abc2midi"},
        "publish_root": str(tmp_path / "publish"),
    }
    return build_config(raw, {})


def test_cli_media_renderer_is_none_without_media_cas_root(tmp_path: Any) -> None:
    from foundationscale.agentic_rl.cli import _media_renderer

    config = _cli_config(tmp_path, "gemma4", None)
    assert _media_renderer(config, load_processor=lambda _p: pytest.fail("loaded")) is None


def test_cli_media_renderer_wires_processor_and_cas_root(tmp_path: Any) -> None:
    from foundationscale.agentic_rl.cli import _media_renderer
    from foundationscale.agentic_rl.harness.media_render import MediaPromptRenderer

    cas = tmp_path / "cas"
    cas.mkdir()
    loaded: list[str] = []
    sentinel = object()
    config = _cli_config(tmp_path, "gemma4", str(cas))
    renderer = _media_renderer(config, load_processor=lambda p: (loaded.append(p), sentinel)[1])
    assert isinstance(renderer, MediaPromptRenderer)
    assert renderer.processor is sentinel and renderer.cas_root == str(cas)
    assert loaded == ["some/vlm"]


def test_cli_media_renderer_refuses_non_gemma4_parser_and_missing_root(tmp_path: Any) -> None:
    from foundationscale.agentic_rl.cli import _media_renderer
    from foundationscale.agentic_rl.config import AgenticConfigRefusal

    cas = tmp_path / "cas"
    cas.mkdir()
    with pytest.raises(AgenticConfigRefusal, match="gemma4"):
        _media_renderer(_cli_config(tmp_path, "qwen_xml", str(cas)), load_processor=lambda p: None)
    with pytest.raises(AgenticConfigRefusal, match="not a directory"):
        _media_renderer(
            _cli_config(tmp_path, "gemma4", str(tmp_path / "nope")), load_processor=lambda p: None
        )


def test_identity_falls_back_to_the_tokenizer_like_real_hf_processors():
    tok = SimpleNamespace(name_or_path="org/model", init_kwargs={"revision": "r1"})
    proc = SimpleNamespace(tokenizer=tok, image_token_id=PLACEHOLDER)  # no name_or_path of its own
    identity = processor_identity(proc, processor_kwargs={}, max_pixels=10)
    assert identity["name_or_path"] == "org/model"
    assert identity["revision"] == "r1"


def test_local_checkpoint_gets_a_content_revision_that_tracks_changes(tmp_path):
    (tmp_path / "tokenizer_config.json").write_text('{"a": 1}')
    (tmp_path / "chat_template.jinja").write_text("{{ messages }}")
    proc = SimpleNamespace(
        tokenizer=SimpleNamespace(name_or_path=str(tmp_path)), image_token_id=PLACEHOLDER
    )
    first = processor_identity(proc, processor_kwargs={}, max_pixels=10)["revision"]
    assert first.startswith("local-sha256:")
    other = tmp_path / "copy"
    other.mkdir()
    (other / "tokenizer_config.json").write_text('{"a": 2}')
    (other / "chat_template.jinja").write_text("{{ messages }}")
    proc2 = SimpleNamespace(
        tokenizer=SimpleNamespace(name_or_path=str(other)), image_token_id=PLACEHOLDER
    )
    assert processor_identity(proc2, processor_kwargs={}, max_pixels=10)["revision"] != first


def test_recompute_accepts_equal_spans_after_a_json_round_trip(tmp_path):
    """Recorded spans come back as a list after JSON; recomputed ones are a tuple."""
    import torch

    from foundationscale.agentic_rl.media_sidecar import recompute_modality_kwargs

    ids = [5, PLACEHOLDER, PLACEHOLDER, PLACEHOLDER, 6]
    sidecar = PromptMediaSidecar.from_json(
        json.loads(json.dumps(_sidecar(tmp_path, ids).to_json()))
    )

    class FakeProcessor:
        name_or_path = "org/model"
        revision = "abc"
        image_token_id = PLACEHOLDER

        def apply_chat_template(self, messages, **kwargs):
            return {"input_ids": [ids], "pixel_values": torch.zeros(1, 3, 2, 2)}

    try:
        recompute_modality_kwargs(sidecar, FakeProcessor(), str(tmp_path), ids)
    except MediaSidecarRefusal as exc:
        assert "placeholder_spans" not in str(exc), str(exc)


def test_gemma4_image_position_ids_are_per_image():
    from foundationscale.agentic_rl.media_sidecar import modality_key_kind

    assert modality_key_kind("image_position_ids") == "image"
    assert modality_key_kind("pixel_values") == "image"
    assert modality_key_kind("mm_token_type_ids") == "token"
    assert modality_key_kind("rope_position_ids") == "token"


def test_recompute_asks_the_processor_for_tensors(tmp_path):
    import torch

    from foundationscale.agentic_rl.media_sidecar import recompute_modality_kwargs

    ids = [5, PLACEHOLDER, PLACEHOLDER, PLACEHOLDER, 6]
    sidecar = _sidecar(tmp_path, ids)
    seen = {}

    class FakeProcessor:
        name_or_path = "org/model"
        revision = "abc"
        image_token_id = PLACEHOLDER

        def apply_chat_template(self, messages, **kwargs):
            seen.update(kwargs)
            return {"input_ids": torch.tensor([ids]), "pixel_values": torch.zeros(1, 3, 2, 2)}

    recompute_modality_kwargs(sidecar, FakeProcessor(), str(tmp_path), ids)
    assert seen["return_tensors"] == "pt"
