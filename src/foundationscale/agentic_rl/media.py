"""MM-1a: the media contract for multimodal agentic RL -- images in a task's prompt.

An :class:`ImageRef` names immutable image bytes by content: ``cas_uri`` is ``sha256/<hex>`` under a
declared content-addressed store root, ``sha256`` is the lowercase hex digest of those bytes, and
``byte_length``/``mime`` describe them. ``anchor_message_index`` names the seed message (a ``user``
message) the image belongs to and ``order`` its position among that task's images. A
:class:`MediaBundle` (``schema_version`` 1) is the ordered tuple of a prompt's images; the processor
fields (expanded token ids, placeholder spans, processor identity) are filled at rollout time by
MM-1b and stay empty here.

Nothing in this module decodes pixels. :func:`verify_image` checks what can be checked from bytes
alone -- the file exists in the store, its size and digest match the reference, its leading magic
bytes match the declared MIME type, and it is within ``max_bytes`` -- and refuses, naming the field,
on any mismatch. :func:`cas_put` is the exporter side: it copies a source image into the store under
its digest and returns the reference. Metadata stays ``str -> str``: media is a typed sibling of
``EpisodeTask.messages``, never an object hidden in metadata.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MEDIA_SCHEMA_VERSION = 1
ALLOWED_MIME = ("image/jpeg", "image/png", "image/webp")
_MAGIC = {
    "image/png": (b"\x89PNG\r\n\x1a\n",),
    "image/jpeg": (b"\xff\xd8\xff",),
    "image/webp": (b"RIFF",),  # + b"WEBP" at offset 8, checked below
}
_HEX64 = re.compile(r"[0-9a-f]{64}")
DEFAULT_MAX_BYTES = 20 * 1024 * 1024


class MediaRefusal(ValueError):
    """A malformed or unverifiable media reference (names the field)."""


def _described(value: object) -> str:
    return f"{type(value).__name__} {value!r}"[:200]


def _int(value: object, *, field: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise MediaRefusal(
            f"ImageRef: field {field!r} is {_described(value)}: expected int >= {minimum}"
        )
    return value


@dataclass(frozen=True)
class ImageRef:
    cas_uri: str
    sha256: str
    byte_length: int
    mime: str
    anchor_message_index: int
    order: int

    def __post_init__(self) -> None:
        if not isinstance(self.sha256, str) or not _HEX64.fullmatch(self.sha256):
            raise MediaRefusal(
                f"ImageRef: field 'sha256' is {_described(self.sha256)}: expected 64 lowercase hex"
            )
        if self.cas_uri != f"sha256/{self.sha256}":
            raise MediaRefusal(
                f"ImageRef: field 'cas_uri' is {_described(self.cas_uri)}: expected "
                f"'sha256/<the sha256 field>' -- a reference must address its bytes by content"
            )
        _int(self.byte_length, field="byte_length", minimum=1)
        if self.mime not in ALLOWED_MIME:
            raise MediaRefusal(
                f"ImageRef: field 'mime' is {_described(self.mime)}: expected one of "
                f"{list(ALLOWED_MIME)}"
            )
        _int(self.anchor_message_index, field="anchor_message_index", minimum=0)
        _int(self.order, field="order", minimum=0)

    def to_json(self) -> dict[str, Any]:
        return {
            "cas_uri": self.cas_uri,
            "sha256": self.sha256,
            "byte_length": self.byte_length,
            "mime": self.mime,
            "anchor_message_index": self.anchor_message_index,
            "order": self.order,
        }

    @classmethod
    def from_json(cls, raw: object) -> ImageRef:
        if not isinstance(raw, Mapping):
            raise MediaRefusal(f"ImageRef: is {_described(raw)}, not a JSON object")
        keys = {"cas_uri", "sha256", "byte_length", "mime", "anchor_message_index", "order"}
        missing, extra = keys - set(raw), set(raw) - keys
        if missing or extra:
            raise MediaRefusal(
                f"ImageRef: keys missing {sorted(missing)} / unknown {sorted(extra)}"
            )
        return cls(**{k: raw[k] for k in keys})


@dataclass(frozen=True)
class MediaBundle:
    """The ordered images of one prompt (``schema_version`` 1)."""

    images: tuple[ImageRef, ...]
    schema_version: int = MEDIA_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != MEDIA_SCHEMA_VERSION:
            raise MediaRefusal(
                f"MediaBundle: field 'schema_version' is {_described(self.schema_version)}: this "
                f"build reads only {MEDIA_SCHEMA_VERSION}"
            )
        images = tuple(self.images) if isinstance(self.images, Sequence) else None
        if not images or not all(isinstance(i, ImageRef) for i in images):
            raise MediaRefusal(
                f"MediaBundle: field 'images' is {_described(self.images)}: expected a non-empty "
                f"sequence of ImageRef"
            )
        if [i.order for i in images] != list(range(len(images))):
            raise MediaRefusal(
                f"MediaBundle: image orders {[i.order for i in images]} must be 0..n-1 in sequence"
            )
        object.__setattr__(self, "images", images)

    def validate_anchors(self, messages: Sequence[Mapping[str, str]]) -> None:
        """Every image must anchor to an existing ``user`` seed message."""
        for image in self.images:
            idx = image.anchor_message_index
            if idx >= len(messages) or messages[idx].get("role") != "user":
                raise MediaRefusal(
                    f"MediaBundle: image {image.order} anchor_message_index={idx} does not name a "
                    f"user seed message (have {[m.get('role') for m in messages]})"
                )

    def to_json(self) -> dict[str, Any]:
        return {"schema_version": self.schema_version, "images": [i.to_json() for i in self.images]}

    @classmethod
    def from_json(cls, raw: object) -> MediaBundle:
        if not isinstance(raw, Mapping):
            raise MediaRefusal(f"MediaBundle: is {_described(raw)}, not a JSON object")
        extra = set(raw) - {"schema_version", "images"}
        if extra:
            raise MediaRefusal(f"MediaBundle: unknown keys {sorted(extra)}")
        images = raw.get("images")
        if not isinstance(images, list):
            raise MediaRefusal(f"MediaBundle: field 'images' is {_described(images)}, not a list")
        return cls(
            images=tuple(ImageRef.from_json(i) for i in images),
            schema_version=raw.get("schema_version", MEDIA_SCHEMA_VERSION),
        )


def cas_path(root: str | os.PathLike[str], ref: ImageRef) -> Path:
    return Path(root) / "sha256" / ref.sha256[:2] / ref.sha256


def _sniff(head: bytes) -> str | None:
    for mime, magics in _MAGIC.items():
        if any(head.startswith(m) for m in magics):
            if mime == "image/webp" and head[8:12] != b"WEBP":
                continue
            return mime
    return None


def verify_image(
    root: str | os.PathLike[str], ref: ImageRef, *, max_bytes: int = DEFAULT_MAX_BYTES
) -> bytes:
    """Read and verify one referenced image; return its bytes or raise MediaRefusal."""
    path = cas_path(root, ref)
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise MediaRefusal(
            f"image {ref.order}: {ref.cas_uri} is unreadable in the store ({exc})"
        ) from None
    if len(data) != ref.byte_length:
        raise MediaRefusal(
            f"image {ref.order}: field 'byte_length' is {ref.byte_length} but the stored bytes are "
            f"{len(data)}"
        )
    if len(data) > max_bytes:
        raise MediaRefusal(f"image {ref.order}: {len(data)} bytes exceeds max_bytes={max_bytes}")
    if hashlib.sha256(data).hexdigest() != ref.sha256:
        raise MediaRefusal(f"image {ref.order}: field 'sha256' does not match the stored bytes")
    if _sniff(data[:16]) != ref.mime:
        raise MediaRefusal(
            f"image {ref.order}: field 'mime' is {ref.mime!r} but the bytes look like "
            f"{_sniff(data[:16])!r}"
        )
    return data


def cas_put(
    root: str | os.PathLike[str],
    source: str | os.PathLike[str],
    *,
    anchor_message_index: int,
    order: int,
) -> ImageRef:
    """Copy ``source`` into the store under its digest (idempotent) and return its reference."""
    data = Path(source).read_bytes()
    mime = _sniff(data[:16])
    if mime is None:
        raise MediaRefusal(f"cas_put: {source} is not a PNG, JPEG or WebP image")
    digest = hashlib.sha256(data).hexdigest()
    ref = ImageRef(f"sha256/{digest}", digest, len(data), mime, anchor_message_index, order)
    target = cas_path(root, ref)
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f"{digest}.tmp.{os.getpid()}")
        shutil.copyfile(source, tmp)
        tmp.replace(target)
    return ref


def dumps(bundle: MediaBundle) -> str:
    return json.dumps(bundle.to_json(), sort_keys=True)
