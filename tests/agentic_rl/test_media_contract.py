"""MM-1a: the media contract (agentic_rl.media) and its plumbing into EpisodeTask / TaskSource."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import struct
import sys
import zlib
from pathlib import Path
from typing import Any

import pytest

from foundationscale.agentic_rl.harness.base import EpisodeTask, HarnessRefusal
from foundationscale.agentic_rl.harness.native_tool_loop import NativeToolLoopRefusal
from foundationscale.agentic_rl.media import (
    ImageRef,
    MediaBundle,
    MediaRefusal,
    cas_path,
    cas_put,
    dumps,
    verify_image,
)
from foundationscale.agentic_rl.tasks import TaskSource, TaskSourceRefusal

_SPEC = importlib.util.spec_from_file_location(
    "_mm1a_loop_helpers", Path(__file__).with_name("test_native_tool_loop.py")
)
assert _SPEC is not None and _SPEC.loader is not None
_H = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _H
_SPEC.loader.exec_module(_H)


def _png(path: Path, width: int = 2) -> Path:
    """A real (tiny) PNG, written without any imaging library."""

    def chunk(kind: bytes, body: bytes) -> bytes:
        return (
            struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))
        )

    raw = b"".join(b"\x00" + b"\x00\x00\x00" * width for _ in range(2))
    ihdr = struct.pack(">IIBBBBB", width, 2, 8, 2, 0, 0, 0)
    data = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw))
    path.write_bytes(data + chunk(b"IEND", b""))
    return path


def _ref(**overrides: Any) -> ImageRef:
    fields: dict[str, Any] = {
        "cas_uri": "sha256/" + "a" * 64, "sha256": "a" * 64, "byte_length": 10,
        "mime": "image/png", "anchor_message_index": 1, "order": 0,
    }  # fmt: skip
    fields.update(overrides)
    return ImageRef(**fields)


MESSAGES = ({"role": "system", "content": "s"}, {"role": "user", "content": "What is shown?"})


def test_cas_put_and_verify_round_trip(tmp_path: Path) -> None:
    root = tmp_path / "cas"
    ref = cas_put(root, _png(tmp_path / "a.png"), anchor_message_index=1, order=0)
    assert ref.mime == "image/png" and ref.cas_uri == f"sha256/{ref.sha256}"
    assert cas_put(root, tmp_path / "a.png", anchor_message_index=1, order=0) == ref  # idempotent
    assert verify_image(root, ref)[:8] == b"\x89PNG\r\n\x1a\n"
    bundle = MediaBundle(images=(ref,))
    assert MediaBundle.from_json(json.loads(dumps(bundle))) == bundle


def test_verify_refuses_tampered_oversized_and_mislabelled_bytes(tmp_path: Path) -> None:
    root = tmp_path / "cas"
    ref = cas_put(root, _png(tmp_path / "a.png"), anchor_message_index=1, order=0)
    with pytest.raises(MediaRefusal, match="max_bytes"):
        verify_image(root, ref, max_bytes=10)
    with pytest.raises(MediaRefusal, match="'mime'"):
        verify_image(root, ImageRef(**{**ref.to_json(), "mime": "image/jpeg"}))
    path = cas_path(root, ref)
    path.write_bytes(path.read_bytes()[:-1] + b"X")  # same length, different bytes
    with pytest.raises(MediaRefusal, match="'sha256' does not match"):
        verify_image(root, ref)
    path.write_bytes(b"short")
    with pytest.raises(MediaRefusal, match="'byte_length'"):
        verify_image(root, ref)
    path.unlink()
    with pytest.raises(MediaRefusal, match="unreadable"):
        verify_image(root, ref)
    (tmp_path / "x.txt").write_text("not an image")
    with pytest.raises(MediaRefusal, match="not a PNG"):
        cas_put(root, tmp_path / "x.txt", anchor_message_index=1, order=0)


@pytest.mark.parametrize(
    ("overrides", "fragment"),
    [
        ({"sha256": "XYZ"}, "'sha256'"),
        ({"cas_uri": "file:///etc/passwd"}, "'cas_uri'"),
        ({"byte_length": 0}, "'byte_length'"),
        ({"byte_length": True}, "'byte_length'"),
        ({"mime": "image/gif"}, "'mime'"),
        ({"anchor_message_index": -1}, "'anchor_message_index'"),
        ({"order": -1}, "'order'"),
    ],
)
def test_image_ref_refusals(overrides: dict[str, Any], fragment: str) -> None:
    with pytest.raises(MediaRefusal, match=fragment):
        _ref(**overrides)


def test_bundle_and_json_refusals() -> None:
    with pytest.raises(MediaRefusal, match="non-empty"):
        MediaBundle(images=())
    with pytest.raises(MediaRefusal, match="0..n-1"):
        MediaBundle(images=(_ref(order=1),))
    with pytest.raises(MediaRefusal, match="schema_version"):
        MediaBundle(images=(_ref(),), schema_version=2)
    with pytest.raises(MediaRefusal, match="not a JSON object"):
        MediaBundle.from_json([1])
    with pytest.raises(MediaRefusal, match="unknown keys"):
        MediaBundle.from_json({"images": [], "pixels": "..."})
    with pytest.raises(MediaRefusal, match="not a list"):
        MediaBundle.from_json({"images": "x"})
    with pytest.raises(MediaRefusal, match="keys missing"):
        ImageRef.from_json({"sha256": "a" * 64})
    with pytest.raises(MediaRefusal, match="not a JSON object"):
        ImageRef.from_json("x")


def test_episode_task_requires_user_anchors_and_keeps_text_tasks_unchanged() -> None:
    task = EpisodeTask(
        uid="t", session_id="t", messages=MESSAGES, prompt_media=MediaBundle((_ref(),))
    )
    assert task.prompt_media is not None and task.metadata == {}
    assert EpisodeTask(uid="t", session_id="t", messages=MESSAGES).prompt_media is None
    with pytest.raises(HarnessRefusal, match="does not name a user seed message"):
        EpisodeTask(
            uid="t", session_id="t", messages=MESSAGES,
            prompt_media=MediaBundle((_ref(anchor_message_index=0),)),
        )  # fmt: skip
    with pytest.raises(HarnessRefusal, match="expected None or"):
        EpisodeTask(uid="t", session_id="t", messages=MESSAGES, prompt_media={"images": []})  # type: ignore[arg-type]


def test_task_source_reads_prompt_media_and_names_bad_fields(tmp_path: Path) -> None:
    good = {
        "uid": "a",
        "messages": list(MESSAGES),
        "prompt_media": MediaBundle((_ref(),)).to_json(),
    }
    path = tmp_path / "tasks.jsonl"
    path.write_text(json.dumps(good) + "\n")
    source = TaskSource(path=str(path), seed=0)
    assert source.tasks[0].prompt_media == MediaBundle((_ref(),))
    bad = {**good, "prompt_media": {"images": [{"sha256": "a"}]}}
    path.write_text(json.dumps(bad) + "\n")
    with pytest.raises(TaskSourceRefusal, match="field 'prompt_media'"):
        TaskSource(path=str(path), seed=0)


def test_the_text_loop_refuses_image_tasks_until_mm1b() -> None:
    task = EpisodeTask(
        uid="t", session_id="t", messages=MESSAGES, prompt_media=MediaBundle((_ref(),))
    )
    loop = _H._loop()
    env = _H.FakeEnvironment(execute_fn=lambda command: _H._exec_result(""))
    client = _H.ScriptedClient([_H._generation(_H._submit_call_text("x"))])
    with pytest.raises(NativeToolLoopRefusal, match="MM-1b"):
        asyncio.run(loop.run_episode(task, client=client, env=env, budget=_H._budget()))


def test_a_riff_file_that_is_not_webp_is_not_an_image(tmp_path: Path) -> None:
    wav = tmp_path / "a.wav"
    wav.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 16)
    with pytest.raises(MediaRefusal, match="not a PNG"):
        cas_put(tmp_path / "cas", wav, anchor_message_index=1, order=0)
    webp = tmp_path / "a.webp"
    webp.write_bytes(b"RIFF\x24\x00\x00\x00WEBPVP8 " + b"\x00" * 16)
    assert cas_put(tmp_path / "cas", webp, anchor_message_index=1, order=0).mime == "image/webp"
