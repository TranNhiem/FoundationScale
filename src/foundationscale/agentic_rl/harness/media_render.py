"""Processor-owned multimodal prompts and checked chat generation for one episode."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from io import BytesIO
from typing import Any

from PIL import Image

from foundationscale.agentic_rl import media
from foundationscale.agentic_rl.harness.base import Generation, SamplingParams

__all__ = ("MediaGenerationClient", "MediaPromptRenderer")


def _input_ids(output: Any) -> list[int]:
    if isinstance(output, Mapping):
        output = output.get("input_ids")
    if hasattr(output, "tolist"):
        output = output.tolist()
    if isinstance(output, Sequence) and len(output) == 1 and isinstance(output[0], list):
        output = output[0]
    if not isinstance(output, Sequence) or isinstance(output, (str, bytes)):
        raise media.MediaRefusal(
            "MediaPromptRenderer: field 'processor' returned no input_ids sequence"
        )
    ids = list(output)
    if not all(type(token) is int for token in ids):
        raise media.MediaRefusal(
            "MediaPromptRenderer: field 'processor' returned non-integer input_ids"
        )
    return ids


async def generate_chat_media(*args: Any, **kwargs: Any) -> Generation:
    """Lazy proxy for engines.chat_media.generate_chat_media (tests patch this name).

    engines.vllm imports the harness package, which imports this module; a top-level import of
    chat_media closed that cycle whenever chat_media was imported first."""
    from foundationscale.agentic_rl.engines import chat_media

    return await chat_media.generate_chat_media(*args, **kwargs)


@dataclass(frozen=True)
class MediaPromptRenderer:
    """An injected processor plus the verified, decoded images of one prepared episode."""

    processor: Any
    cas_root: str | os.PathLike[str]
    processor_kwargs: Mapping[str, Any] = field(default_factory=dict)
    max_pixels: int = 16_000_000
    _bundle: media.MediaBundle | None = field(default=None, repr=False, compare=False)
    _images: tuple[Image.Image, ...] | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if type(self.max_pixels) is not int or self.max_pixels < 1:
            raise media.MediaRefusal(
                f"MediaPromptRenderer: field 'max_pixels' is {self.max_pixels!r}: expected int >= 1"
            )

    def prepare(
        self,
        messages: Sequence[Mapping[str, Any]],
        bundle: media.MediaBundle,
    ) -> MediaPromptRenderer:
        """Verify and decode every image once; cumulative renders reuse these PIL objects."""
        bundle.validate_anchors(messages)
        decoded: list[Image.Image] = []
        for ref in bundle.images:
            raw = media.verify_image(self.cas_root, ref)
            try:
                with Image.open(BytesIO(raw)) as source:
                    pixels = source.width * source.height
                    if pixels > self.max_pixels:
                        raise media.MediaRefusal(
                            f"image {ref.order}: {pixels} pixels exceeds "
                            f"max_pixels={self.max_pixels}"
                        )
                    source.load()
                    image = source.convert("RGB")
            except OSError as exc:
                raise media.MediaRefusal(
                    f"image {ref.order}: field 'cas_uri' does not decode as an image: {exc}"
                ) from exc
            decoded.append(image)
        return replace(self, _bundle=bundle, _images=tuple(decoded))

    def render(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools_schema: Sequence[Mapping[str, Any]],
        *,
        add_generation_prompt: bool,
    ) -> list[int]:
        if self._bundle is None or self._images is None:
            raise media.MediaRefusal("MediaPromptRenderer: prepare(...) must precede render(...)")
        anchored: dict[int, list[Image.Image]] = {}
        for ref, image in zip(self._bundle.images, self._images, strict=True):
            anchored.setdefault(ref.anchor_message_index, []).append(image)
        rendered: list[dict[str, Any]] = []
        for index, message in enumerate(messages):
            text = message.get("content")
            if not isinstance(text, str):
                raise media.MediaRefusal(
                    f"MediaPromptRenderer: messages[{index}].content is not a str"
                )
            # Same order as chat_media._openai_messages: text, then bundle-order images.
            parts: list[dict[str, Any]] = [{"type": "text", "text": text}]
            parts.extend({"type": "image", "image": image} for image in anchored.get(index, ()))
            rendered.append({"role": message.get("role"), "content": parts})
        options = {"tokenize": True, "return_dict": True, **dict(self.processor_kwargs)}
        output = self.processor.apply_chat_template(
            rendered,
            tools=tools_schema or None,
            add_generation_prompt=add_generation_prompt,
            **options,
        )
        return _input_ids(output)


@dataclass(frozen=True)
class MediaGenerationClient:
    """Preserve GenerationClient's interface while transporting canonical chat messages."""

    vllm_client: Any
    messages: list[dict[str, Any]]
    bundle: media.MediaBundle
    cas_root: str | os.PathLike[str]
    tools: Sequence[Mapping[str, Any]] = ()

    async def generate(self, prompt_ids: Sequence[int], sampling: SamplingParams) -> Generation:
        return await generate_chat_media(
            self.vllm_client,
            self.messages,
            self.bundle,
            self.cas_root,
            expected_prompt_ids=prompt_ids,
            sampling=sampling,
            tools=self.tools,
        )
