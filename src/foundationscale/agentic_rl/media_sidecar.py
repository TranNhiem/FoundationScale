"""Serializable prompt-media evidence; tensors are recomputed, never stored in attempts."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from types import MappingProxyType
from typing import Any

from foundationscale.agentic_rl import media
from foundationscale.agentic_rl.media import MediaBundle, MediaRefusal


class MediaSidecarRefusal(MediaRefusal):
    """Invalid sidecar evidence or processor drift; the message names the field."""


class PromptTokenIdsRefusal(MediaSidecarRefusal):
    """Recomputed processor ids disagree with the installed prompt ids."""


_PER_TOKEN_KEYS = frozenset(
    {
        "mm_token_type_ids",
        "position_ids",
        "mm_position_ids",
        "rope_position_ids",
    }
)
_PER_IMAGE_KEYS = frozenset(
    {
        "pixel_values",
        "image_grid_thw",
        "image_sizes",
        "image_sizes_per_row",
        "num_images",
        "num_tiles",
        "pixel_attention_mask",
        "patch_attention_mask",
        "aspect_ratio_ids",
        "aspect_ratio_mask",
        "image_token_indices",
        # Gemma-4: one (num_patches, 2) block of 2-D patch positions PER IMAGE, like pixel_values.
        # Measured on the real processor twice (preference_trainer, 2026-10-11; GPU smoke
        # 2026-12-01: shape (1, 2520, 2) for one image). Not per-token despite the name.
        "image_position_ids",
    }
)
_UNSUPPORTED_KEYS = frozenset(
    {
        "input_features",
        "input_features_mask",
        "feature_attention_mask",
        "pixel_values_videos",
        "video_grid_thw",
    }
)


def modality_key_kind(key: str) -> str:
    """Return explicit processor/model-family semantics; never inspect shapes."""
    if key in _UNSUPPORTED_KEYS:
        raise MediaSidecarRefusal(
            f"modality key {key!r}: audio/video conditioning is unsupported; "
            "refusing before collation"
        )
    if key in _PER_IMAGE_KEYS:  # before the *_position_ids suffix rule (image_position_ids)
        return "image"
    if key in _PER_TOKEN_KEYS or key.endswith("_position_ids"):
        return "token"
    raise MediaSidecarRefusal(
        f"modality key {key!r}: no declared per-token/per-image kind; "
        "refusing an ambiguous processor output"
    )


class RecomputedModalityRow(dict[str, Any]):
    """One recomputed row with immutable semantic metadata for the collator."""

    def __init__(
        self,
        values: Mapping[str, Any],
        *,
        key_kinds: Mapping[str, str] | None = None,
        modality: str = "image",
    ) -> None:
        if modality != "image":
            raise MediaSidecarRefusal(f"modality: {modality!r}; only image sidecars are supported")
        supplied = dict(key_kinds or {})
        kinds: dict[str, str] = {}
        for key in values:
            canonical = modality_key_kind(key)
            if key in supplied and supplied[key] != canonical:
                raise MediaSidecarRefusal(
                    f"modality key {key!r}: adapter declared {supplied[key]!r}, "
                    f"registry declares {canonical!r}"
                )
            kinds[key] = canonical
        super().__init__(values)
        self.key_kinds = MappingProxyType(kinds)
        self.modality = modality


def prompt_ids_digest(ids: Sequence[int]) -> str:
    payload = json.dumps(list(ids), separators=(",", ":")).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def validate_text_row_declaration(
    *, modality: str, prompt_ids: Sequence[int], recorded_sha256: str
) -> None:
    if modality != "text":
        raise MediaSidecarRefusal(
            f"media_modality: expected 'text' for a zero-image row, got {modality!r}"
        )
    actual = prompt_ids_digest(prompt_ids)
    if recorded_sha256 != actual:
        raise MediaSidecarRefusal(
            f"media_prompt_ids_sha256: recorded {recorded_sha256!r}, actual {actual!r}"
        )


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    return value


def _thaw(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _thaw(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw(item) for item in value]
    return value


def _ids(value: Any, *, field: str) -> tuple[int, ...]:
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, list) and len(value) == 1 and isinstance(value[0], list):
        value = value[0]
    if not isinstance(value, (list, tuple)) or any(type(item) is not int for item in value):
        raise MediaSidecarRefusal(f"{field}: expected one rank of integer input_ids")
    return tuple(value)


@dataclass(frozen=True)
class PromptMediaSidecar:
    bundle_json: Mapping[str, Any]
    processor_identity: Mapping[str, Any]
    seed_messages: tuple[Mapping[str, str], ...]
    tools_schema: tuple[Mapping[str, Any], ...]
    prompt_ids_sha256: str
    placeholder_spans: tuple[Mapping[str, int], ...]
    modality: str = "image"

    def __post_init__(self) -> None:
        if self.modality != "image":
            raise MediaSidecarRefusal(f"modality: {self.modality!r}; audio/video are not supported")
        for name in ("bundle_json", "processor_identity"):
            value = getattr(self, name)
            if not isinstance(value, Mapping):
                raise MediaSidecarRefusal(f"{name}: expected a JSON object")
            object.__setattr__(self, name, _freeze(value))
        for name in ("seed_messages", "tools_schema", "placeholder_spans"):
            object.__setattr__(self, name, _freeze(getattr(self, name)))
        try:
            json.dumps(self.to_json(), allow_nan=False, sort_keys=True)
        except (TypeError, ValueError) as exc:
            raise MediaSidecarRefusal(f"sidecar JSON: {exc}") from None

        bundle = MediaBundle.from_json(_thaw(self.bundle_json))
        if not isinstance(self.seed_messages, tuple):
            raise MediaSidecarRefusal("seed_messages: expected a sequence")
        for index, message in enumerate(self.seed_messages):
            if not isinstance(message, Mapping) or set(message) != {"role", "content"}:
                raise MediaSidecarRefusal(f"seed_messages[{index}]: expected role/content only")
            if any(not isinstance(message[key], str) for key in ("role", "content")):
                raise MediaSidecarRefusal(f"seed_messages[{index}]: role/content must be strings")
        bundle.validate_anchors(self.seed_messages)

        if not isinstance(self.tools_schema, tuple) or any(
            not isinstance(tool, Mapping) for tool in self.tools_schema
        ):
            raise MediaSidecarRefusal("tools_schema: expected a sequence of JSON objects")
        if (
            not isinstance(self.prompt_ids_sha256, str)
            or len(self.prompt_ids_sha256) != 64
            or any(c not in "0123456789abcdef" for c in self.prompt_ids_sha256)
        ):
            raise MediaSidecarRefusal("prompt_ids_sha256: expected a lowercase SHA-256 digest")
        if not isinstance(self.placeholder_spans, tuple) or len(self.placeholder_spans) != len(
            bundle.images
        ):
            raise MediaSidecarRefusal("placeholder_spans: expected one span per bundled image")

        previous_end = 0
        for order, span in enumerate(self.placeholder_spans):
            if not isinstance(span, Mapping) or set(span) != {
                "image_order",
                "start",
                "end",
            }:
                raise MediaSidecarRefusal(f"placeholder_spans[{order}]: invalid keys")
            if any(type(span[key]) is not int for key in span):
                raise MediaSidecarRefusal(f"placeholder_spans[{order}]: values must be integers")
            if span["image_order"] != order or not (previous_end <= span["start"] < span["end"]):
                raise MediaSidecarRefusal(f"placeholder_spans[{order}]: invalid order or bounds")
            previous_end = span["end"]

        identity = self.processor_identity
        for key in ("name_or_path", "revision"):
            if not isinstance(identity.get(key), str) or not identity[key]:
                raise MediaSidecarRefusal(f"processor_identity.{key}: expected a non-empty string")
        if not isinstance(identity.get("processor_kwargs"), Mapping):
            raise MediaSidecarRefusal("processor_identity.processor_kwargs: expected an object")
        if type(identity.get("placeholder_token_id")) is not int:
            raise MediaSidecarRefusal("processor_identity.placeholder_token_id: expected an int")

    def to_json(self) -> dict[str, Any]:
        return {
            "bundle_json": _thaw(self.bundle_json),
            "processor_identity": _thaw(self.processor_identity),
            "seed_messages": _thaw(self.seed_messages),
            "tools_schema": _thaw(self.tools_schema),
            "prompt_ids_sha256": self.prompt_ids_sha256,
            "placeholder_spans": _thaw(self.placeholder_spans),
            "modality": self.modality,
        }

    @classmethod
    def from_json(cls, raw: object) -> PromptMediaSidecar:
        if not isinstance(raw, Mapping):
            raise MediaSidecarRefusal("sidecar: expected a JSON object")
        keys = {
            "bundle_json",
            "processor_identity",
            "seed_messages",
            "tools_schema",
            "prompt_ids_sha256",
            "placeholder_spans",
            "modality",
        }
        if set(raw) != keys:
            raise MediaSidecarRefusal(
                f"sidecar: missing keys {sorted(keys - set(raw))}; "
                f"unknown keys {sorted(set(raw) - keys)}"
            )
        return cls(**{key: raw[key] for key in keys})


def _decode(data: bytes, identity: Mapping[str, Any], order: int) -> Any:
    from PIL import Image

    policy = identity.get("decode_policy", {})
    with Image.open(BytesIO(data)) as source:
        if source.width * source.height > policy.get("max_pixels", 0):
            raise MediaSidecarRefusal(f"decode_policy.max_pixels: image {order} exceeds the limit")
        return source.convert(policy.get("mode", "RGB"))


def _spans(ids: tuple[int, ...], token_id: int) -> tuple[dict[str, int], ...]:
    spans: list[dict[str, int]] = []
    start: int | None = None
    for position, token in enumerate((*ids, -1)):
        if token == token_id and start is None:
            start = position
        elif token != token_id and start is not None:
            spans.append({"image_order": len(spans), "start": start, "end": position})
            start = None
    return tuple(spans)


def recompute_modality_kwargs(
    sidecar: PromptMediaSidecar,
    processor: Any,
    cas_root: str,
    expected_prompt_ids: Sequence[int],
) -> tuple[RecomputedModalityRow, int]:
    """Verify CAS bytes, reproduce the processor call, and declare every key."""
    if not isinstance(sidecar, PromptMediaSidecar):
        raise MediaSidecarRefusal("prompt_media: expected PromptMediaSidecar")
    if sidecar.modality != "image":
        raise MediaSidecarRefusal(
            f"modality: {sidecar.modality!r}; refusing before processor collation"
        )

    identity = sidecar.processor_identity
    for key in ("name_or_path", "revision"):
        actual = _processor_attr(processor, key)
        if actual != identity[key]:
            raise MediaSidecarRefusal(
                f"processor_identity.{key}: recorded {identity[key]!r}, loaded {actual!r}"
            )

    bundle = MediaBundle.from_json(_thaw(sidecar.bundle_json))
    max_bytes = identity.get("max_bytes", media.DEFAULT_MAX_BYTES)
    decoded = [
        _decode(
            media.verify_image(cas_root, ref, max_bytes=max_bytes),
            identity,
            ref.order,
        )
        for ref in bundle.images
    ]
    by_anchor: dict[int, list[Any]] = {}
    for ref, image in zip(bundle.images, decoded, strict=True):
        by_anchor.setdefault(ref.anchor_message_index, []).append(image)

    messages = []
    for index, message in enumerate(sidecar.seed_messages):
        content = [{"type": "text", "text": message["content"]}]
        content.extend({"type": "image", "image": image} for image in by_anchor.get(index, []))
        messages.append({"role": message["role"], "content": content})

    outputs = processor.apply_chat_template(
        messages,
        tools=_thaw(sidecar.tools_schema) or None,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        # Without it the processor returns token-level keys (mm_token_type_ids) as Python lists
        # and only the image processor's pixel_values as tensors (GPU smoke 2026-12-01).
        return_tensors="pt",
        **_thaw(identity["processor_kwargs"]),
    )
    if not isinstance(outputs, Mapping) or "input_ids" not in outputs:
        raise MediaSidecarRefusal("media_processor: processor output lacks input_ids")

    actual_ids = _ids(outputs["input_ids"], field="prompt_token_ids")
    expected_ids = tuple(expected_prompt_ids)
    if actual_ids != expected_ids:
        raise PromptTokenIdsRefusal(
            f"prompt_token_ids: expected length={len(expected_ids)} "
            f"digest={prompt_ids_digest(expected_ids)}, actual "
            f"length={len(actual_ids)} digest={prompt_ids_digest(actual_ids)}"
        )
    if prompt_ids_digest(actual_ids) != sidecar.prompt_ids_sha256:
        raise PromptTokenIdsRefusal(
            f"prompt_ids_sha256: recorded {sidecar.prompt_ids_sha256}, "
            f"recomputed {prompt_ids_digest(actual_ids)}"
        )

    actual_spans = _spans(actual_ids, identity["placeholder_token_id"])
    # Compare as lists of plain dicts: _thaw returns a list, _spans a tuple, and list != tuple even
    # when every span is identical (GPU smoke 2026-12-01 refused equal spans on that alone).
    if [dict(span) for span in actual_spans] != [
        dict(span) for span in _thaw(sidecar.placeholder_spans)
    ]:
        raise MediaSidecarRefusal(
            f"placeholder_spans: recorded "
            f"{_thaw(sidecar.placeholder_spans)!r}, recomputed {actual_spans!r}"
        )

    excluded = {"input_ids", "attention_mask", "placeholder_spans"}
    values = {key: value for key, value in outputs.items() if key not in excluded}
    return RecomputedModalityRow(values, modality=sidecar.modality), len(decoded)


# --- producer side (MM-1b 2c): episode -> sidecar -> optional batch columns -------------

MEDIA_SIDECAR_KEY = "media_sidecar"
MEDIA_COLUMNS = ("media_sidecar", "media_modality", "media_prompt_ids_sha256")


def placeholder_token_id(processor: Any) -> int:
    """The processor's image placeholder token id; refuse rather than guess."""
    token_id = getattr(processor, "image_token_id", None)
    if type(token_id) is int:
        return token_id
    token = getattr(processor, "image_token", None)
    tokenizer = getattr(processor, "tokenizer", None)
    if isinstance(token, str) and tokenizer is not None:
        converted = tokenizer.convert_tokens_to_ids(token)
        unk = getattr(tokenizer, "unk_token_id", None)
        # An unregistered token resolves to unk_token_id, not -1: that is not a placeholder.
        if type(converted) is int and converted >= 0 and converted != unk:
            return converted
    raise MediaSidecarRefusal(
        "processor_identity.placeholder_token_id: the processor exposes neither "
        "image_token_id nor a convertible image_token"
    )


def _processor_attr(processor: Any, key: str) -> Any:
    """One reader for processor identity, used by BOTH the producer and recompute_modality_kwargs.

    Hugging Face multimodal processors carry name_or_path on their tokenizer, not on the processor
    object (GPU smoke 2026-12-01 refused on a real Gemma-4 processor). Lookup order: processor
    attribute, processor.init_kwargs, tokenizer attribute, tokenizer.init_kwargs."""
    for obj in (processor, getattr(processor, "tokenizer", None)):
        if obj is None:
            continue
        value = getattr(obj, key, None)
        if value is None:
            value = (getattr(obj, "init_kwargs", None) or {}).get(key)
        if value is not None:
            return value
    if key == "revision":
        return _local_processor_fingerprint(_processor_attr(processor, "name_or_path"))
    return None


# Files that determine how a processor turns messages + images into prompt ids.
_PROCESSOR_FILES = (
    "chat_template.jinja",
    "chat_template.json",
    "preprocessor_config.json",
    "processor_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
)


@lru_cache(maxsize=16)
def _local_fingerprint_cached(path: str) -> str | None:
    root = Path(path).resolve()
    if not root.is_dir():
        return None
    digest = hashlib.sha256()
    found = False
    for name in _PROCESSOR_FILES:
        file = root / name
        if file.is_file():
            found = True
            digest.update(name.encode() + b"\0")
            with file.open("rb") as handle:
                for block in iter(lambda: handle.read(1 << 20), b""):
                    digest.update(block)
    return f"local-sha256:{digest.hexdigest()}" if found else None


def _local_processor_fingerprint(name_or_path: Any) -> str | None:
    """A revision for processors loaded from a local directory (Hugging Face reports none).

    GPU smoke 2026-12-01 refused on a local Gemma-4 checkpoint with revision None. The digest of the
    processor-defining files pins exactly what produced the prompt ids; producer and trainer derive
    it the same way, so a changed checkpoint between rollout and training still refuses."""
    return _local_fingerprint_cached(name_or_path) if isinstance(name_or_path, str) else None


def processor_identity(
    processor: Any, *, processor_kwargs: Mapping[str, Any], max_pixels: int
) -> dict[str, Any]:
    """What the trainer must reload to reproduce the rollout's prompt tokens exactly."""
    name = _processor_attr(processor, "name_or_path")
    if not isinstance(name, str) or not name:
        raise MediaSidecarRefusal(
            "processor_identity.name_or_path: the processor does not name its source"
        )
    revision = _processor_attr(processor, "revision")
    return {
        "name_or_path": name,
        "revision": revision,
        "decode_policy": {"max_pixels": max_pixels, "mode": "RGB"},
        "placeholder_token_id": placeholder_token_id(processor),
        "processor_kwargs": dict(processor_kwargs),
    }


def build_prompt_sidecar(
    *,
    bundle: MediaBundle,
    identity: Mapping[str, Any],
    seed_messages: Sequence[Mapping[str, Any]],
    tools_schema: Sequence[Mapping[str, Any]],
    prompt_ids: Sequence[int],
) -> PromptMediaSidecar:
    """The sidecar for one media episode's initial prompt (its scored prompt_token_ids)."""
    ids = _ids(list(prompt_ids), field="prompt_token_ids")
    messages = tuple({"role": m["role"], "content": m["content"]} for m in seed_messages)
    return PromptMediaSidecar(
        bundle_json=bundle.to_json(),
        processor_identity=dict(identity),
        seed_messages=messages,
        tools_schema=tuple(tools_schema),
        prompt_ids_sha256=prompt_ids_digest(ids),
        placeholder_spans=_spans(ids, identity["placeholder_token_id"]),
    )


def attach_media_columns(batch: Any, trajectories: Sequence[Any]) -> Any:
    """Add the trainer's optional media columns iff any row carries a sidecar.

    ``trajectories`` must be the exact sequence ``batch`` was flattened from (same rows,
    same order). Text-only batches are returned unchanged (byte-identical columns). In a
    mixed batch every text row gets an explicit ``"text"`` declaration plus the digest of
    its own prompt ids, so None is never read as proof that a row is text-only."""
    from foundationscale.rl.interfaces import ExperienceBatch

    raws = [t.metadata.get(MEDIA_SIDECAR_KEY) for t in trajectories]
    if not any(raws):
        return batch
    prompts = batch.columns["prompt_token_ids"]
    if len(prompts) != len(trajectories):
        raise MediaSidecarRefusal(
            f"attach_media_columns: {len(trajectories)} trajectories for a batch of "
            f"{len(prompts)} rows"
        )
    sidecars: list[PromptMediaSidecar | None] = []
    modalities: list[str] = []
    digests: list[str] = []
    for row, (raw, prompt) in enumerate(zip(raws, prompts, strict=True)):
        digest = prompt_ids_digest(prompt)
        if raw:
            sidecar = PromptMediaSidecar.from_json(json.loads(raw))
            if sidecar.prompt_ids_sha256 != digest:
                raise MediaSidecarRefusal(
                    f"attach_media_columns: row {row}: sidecar prompt digest does not match "
                    "the row's prompt_token_ids (the scored prompt is not the rendered one)"
                )
            sidecars.append(sidecar)
            modalities.append(sidecar.modality)
        else:
            sidecars.append(None)
            modalities.append("text")
        digests.append(digest)
    columns = dict(batch.columns)
    columns.update(
        media_sidecar=tuple(sidecars),
        media_modality=tuple(modalities),
        media_prompt_ids_sha256=tuple(digests),
    )
    return ExperienceBatch(columns=columns, required=batch.required)
