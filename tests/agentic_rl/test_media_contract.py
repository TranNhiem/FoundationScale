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
    with pytest.raises(NativeToolLoopRefusal, match="media_renderer"):
        asyncio.run(loop.run_episode(task, client=client, env=env, budget=_H._budget()))


def test_a_riff_file_that_is_not_webp_is_not_an_image(tmp_path: Path) -> None:
    wav = tmp_path / "a.wav"
    wav.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 16)
    with pytest.raises(MediaRefusal, match="not a PNG"):
        cas_put(tmp_path / "cas", wav, anchor_message_index=1, order=0)
    webp = tmp_path / "a.webp"
    webp.write_bytes(b"RIFF\x24\x00\x00\x00WEBPVP8 " + b"\x00" * 16)
    assert cas_put(tmp_path / "cas", webp, anchor_message_index=1, order=0).mime == "image/webp"


def test_hardening_symlinks_fifos_oversize_and_poisoned_objects(tmp_path: Path) -> None:
    import os

    root = tmp_path / "cas"
    src = _png(tmp_path / "a.png")
    ref = cas_put(root, src, anchor_message_index=1, order=0)
    obj = cas_path(root, ref)
    # A symlinked object is refused even when it points at the right bytes.
    real = tmp_path / "elsewhere.png"
    real.write_bytes(obj.read_bytes())
    obj.unlink()
    obj.symlink_to(real)
    with pytest.raises(MediaRefusal, match="symlink|outside"):
        verify_image(root, ref)
    # cas_put replaces a poisoned (symlinked) object with verified bytes.
    assert cas_put(root, src, anchor_message_index=1, order=0) == ref
    assert not obj.is_symlink() and verify_image(root, ref)
    # A poisoned regular object (wrong bytes) is replaced too.
    obj.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * (ref.byte_length - 8))
    assert cas_put(root, src, anchor_message_index=1, order=0) == ref
    assert verify_image(root, ref)
    # Oversize: refused before reading, on verify and on export.
    with pytest.raises(MediaRefusal, match="max_bytes"):
        verify_image(root, ImageRef(**{**ref.to_json(), "byte_length": 10**9}))
    with pytest.raises(MediaRefusal, match="max_bytes"):
        cas_put(root, src, anchor_message_index=1, order=0, max_bytes=10)
    # FIFOs and other non-regular sources are refused without blocking.
    fifo = tmp_path / "pipe"
    os.mkfifo(fifo)
    with pytest.raises(MediaRefusal, match="not a regular file"):
        cas_put(root, fifo, anchor_message_index=1, order=0)
    # A symlinked store directory is refused.
    shard = obj.parent
    moved = tmp_path / "moved_shard"
    shard.rename(moved)
    shard.symlink_to(moved)
    with pytest.raises(MediaRefusal, match="symlink|outside"):
        verify_image(root, ref)


def test_schema_version_and_key_types_are_strict() -> None:
    good = MediaBundle((_ref(),)).to_json()
    for bad in (True, 1.0):
        with pytest.raises(MediaRefusal, match="schema_version"):
            MediaBundle.from_json({**good, "schema_version": bad})
    with pytest.raises(MediaRefusal, match="unknown keys"):
        MediaBundle.from_json({**good, 1: "x"})
    with pytest.raises(MediaRefusal, match="unknown"):
        ImageRef.from_json({**_ref().to_json(), 2: "x"})


def test_read_limits_cover_growth_and_size(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    import foundationscale.agentic_rl.media as media

    big = tmp_path / "big.png"
    big.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 100)
    with pytest.raises(MediaRefusal, match="exceeds max_bytes"):
        media._read_regular(big, limit=50, label="t")
    real_fstat = os.fstat

    class Small:
        def __init__(self, info: os.stat_result) -> None:
            self.st_mode, self.st_size = info.st_mode, 1  # pretends the file is tiny (it grew)

    monkeypatch.setattr(media.os, "fstat", lambda fd: Small(real_fstat(fd)))
    with pytest.raises(MediaRefusal, match="more than max_bytes"):
        media._read_regular(big, limit=50, label="t")


def test_a_failed_store_write_leaves_no_temporary_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "cas"
    src = _png(tmp_path / "a.png")

    def boom(self: Path, target: Any) -> Any:
        raise OSError("disk full")

    monkeypatch.setattr(Path, "replace", boom)
    with pytest.raises(OSError, match="disk full"):
        cas_put(root, src, anchor_message_index=1, order=0)
    leftovers = [p for p in root.rglob("*") if p.is_file()]
    assert leftovers == []
