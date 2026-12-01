from __future__ import annotations

import hashlib
from types import SimpleNamespace

import pytest
import torch

from foundationscale.agentic_rl.media_sidecar import (
    MediaSidecarRefusal,
    RecomputedModalityRow,
    modality_key_kind,
    prompt_ids_digest,
)
from foundationscale.rl import trainer as trainer_module
from foundationscale.rl.trainer import (
    TrainerRefusal,
    _batch_needs_images,
    _collate_media_rows,
    _expand_modality_kwargs_for_group,
    _load_external_rollout_model,
    _narrow_modality_kwargs_by_row,
)


class Batch:
    def __init__(self, columns, *, declaration=None):
        self.columns = columns
        self.media_declaration = declaration
        self._len = len(next(iter(columns.values()))) if columns else 0

    def __len__(self):
        return self._len

    def column(self, name):
        try:
            return self.columns[name]
        except KeyError:
            raise KeyError(name) from None


def image_row(width: int, colour: int, patches: int, *, marker: int):
    # Deliberately make image_grid_thw.shape == (1, 3) collide with a
    # prompt_width=3 shape heuristic.
    return RecomputedModalityRow(
        {
            "mm_token_type_ids": torch.tensor(
                [[marker + (position % 2) for position in range(width)]],
                dtype=torch.long,
            ),
            "pixel_values": torch.full((patches, 2), colour, dtype=torch.float32),
            "image_grid_thw": torch.tensor([[1, 1, patches]], dtype=torch.long),
        }
    )


def collate_two_rows():
    red = image_row(3, 255, 2, marker=10)
    blue = image_row(2, 1, 3, marker=40)
    return _collate_media_rows(
        [(red, 1), (blue, 1)],
        prompt_widths=[3, 2],
        sequence_width=7,
        device="cpu",
        max_expanded_patches=100,
        max_scoring_bytes=10_000_000,
    )


def digest(tensor):
    return hashlib.sha256(tensor.detach().cpu().numpy().tobytes()).hexdigest()


def test_explicit_key_kinds_and_prompt_width_collision():
    assert modality_key_kind("mm_token_type_ids") == "token"
    # Gemma-4 image_position_ids: one (patches, 2) block per image (measured (1, 2520, 2) on GPU).
    assert modality_key_kind("image_position_ids") == "image"
    assert modality_key_kind("pixel_values") == "image"
    assert modality_key_kind("image_grid_thw") == "image"

    collated = collate_two_rows()
    assert collated.key_kinds["image_grid_thw"] == "image"
    assert collated["image_grid_thw"].shape == (2, 3)
    assert collated["image_grid_thw"].shape[1] != 7
    assert collated["mm_token_type_ids"].shape == (2, 7)
    assert torch.count_nonzero(collated["mm_token_type_ids"][0, 3:]) == 0
    assert torch.count_nonzero(collated["mm_token_type_ids"][1, 2:]) == 0


@pytest.mark.parametrize("key", ["input_features", "pixel_values_videos"])
def test_audio_video_are_refused_before_collation(key):
    with pytest.raises(MediaSidecarRefusal, match="audio/video"):
        RecomputedModalityRow({key: torch.zeros(1, 3)})

    with pytest.raises(MediaSidecarRefusal, match="only image"):
        RecomputedModalityRow({}, modality="audio")


def test_unknown_key_fails_closed_instead_of_shape_guessing():
    with pytest.raises(MediaSidecarRefusal, match="no declared"):
        RecomputedModalityRow({"mystery": torch.zeros(1, 3)})


def test_group_expansion_uses_source_rows_and_lazy_pixels():
    base = collate_two_rows()

    # This is the silent in-bounds failure from the review: both rows come
    # from source 0, so neither may contain source row 1's token metadata.
    expanded = _expand_modality_kwargs_for_group(base, group=2, kept_indices=torch.tensor([0, 1]))
    assert "pixel_values" not in expanded
    for row in range(2):
        assert torch.equal(expanded["mm_token_type_ids"][row], base["mm_token_type_ids"][0])
    narrowed = _narrow_modality_kwargs_by_row(expanded, start=0, end=2)
    assert torch.equal(narrowed["pixel_values"], base["pixel_values"][0:2].repeat(2, 1))
    assert narrowed["image_grid_thw"].shape == (2, 3)

    # Full expansion used to index token row 2 in a two-row source tensor.
    full = _expand_modality_kwargs_for_group(base, group=2, kept_indices=torch.tensor([0, 1, 2, 3]))
    for row, source in enumerate([0, 0, 1, 1]):
        assert torch.equal(full["mm_token_type_ids"][row], base["mm_token_type_ids"][source])


def test_nonmonotonic_subset_and_zero_image_narrowing():
    text = {}
    red = image_row(3, 255, 2, marker=10)
    blue = image_row(2, 1, 3, marker=40)
    base = _collate_media_rows(
        [(red, 1), (text, 0), (blue, 1)],
        prompt_widths=[3, 4, 2],
        sequence_width=6,
        device="cpu",
    )
    expanded = _expand_modality_kwargs_for_group(
        base, group=2, kept_indices=torch.tensor([5, 0, 4])
    )
    selected = _narrow_modality_kwargs_by_row(expanded, start=0, end=3)

    assert selected.image_counts == (1, 1, 1)
    assert torch.equal(selected["pixel_values"][0:3], base["pixel_values"][2:5])
    assert torch.equal(selected["pixel_values"][3:5], base["pixel_values"][0:2])
    assert torch.equal(selected["pixel_values"][5:8], base["pixel_values"][2:5])
    for row, source in enumerate([2, 0, 2]):
        assert torch.equal(selected["mm_token_type_ids"][row], base["mm_token_type_ids"][source])

    zero_only = _narrow_modality_kwargs_by_row(base, start=1, end=2)
    assert zero_only["pixel_values"].shape[0] == 0
    assert zero_only["image_grid_thw"].shape == (0, 3)
    crossing = _narrow_modality_kwargs_by_row(base, start=1, end=3)
    assert crossing["pixel_values"].shape[0] == 3
    assert crossing.row_blocks["pixel_values"] == ((0, 0), (0, 3))


def test_expansion_is_bounded_by_microbatch_and_admission():
    base = collate_two_rows()
    expanded = _expand_modality_kwargs_for_group(base, group=8, kept_indices=torch.arange(16))
    assert all(value.device.type == "cpu" for value in base.values())
    assert "pixel_values" not in expanded

    one = _narrow_modality_kwargs_by_row(expanded, start=0, end=1)
    assert one["pixel_values"].shape[0] == 2
    two = _narrow_modality_kwargs_by_row(expanded, start=0, end=2)
    assert two["pixel_values"].shape[0] == 4

    # Limits are snapshotted at expansion; admission runs on the expanded view.
    expanded.max_expanded_patches = 3
    with pytest.raises(TrainerRefusal, match="media_max_expanded_patches"):
        _narrow_modality_kwargs_by_row(expanded, start=0, end=2)

    expanded.max_expanded_patches = 100
    expanded.max_scoring_bytes = 1
    with pytest.raises(TrainerRefusal, match="old/current/reference"):
        _narrow_modality_kwargs_by_row(expanded, start=0, end=1)


@pytest.mark.parametrize("empty", [False, True])
def test_media_classification_precedes_model_loading(empty):
    batch = Batch(
        {"media_sidecar": [] if empty else [object()]},
        declaration="image",
    )
    calls = []

    def loader(*, needs_images, **kwargs):
        calls.append((needs_images, kwargs))
        if needs_images and not kwargs["pixel_capable"]:
            raise SystemExit(96)
        return "media-capable-model"

    owner = SimpleNamespace()
    if empty:
        with pytest.raises(SystemExit) as error:
            _load_external_rollout_model(
                owner,
                batch,
                samples=[],
                declared_media=False,
                loader=loader,
                pixel_capable=False,
            )
        assert error.value.code == 96
    else:
        assert (
            _load_external_rollout_model(
                owner,
                batch,
                samples=[object()],
                declared_media=False,
                loader=loader,
                pixel_capable=True,
            )
            == "media-capable-model"
        )
    assert calls[0][0] is True
    assert _batch_needs_images(batch, samples=[], declared_media=False)


def test_text_only_empty_declaration_does_not_request_images():
    batch = Batch({}, declaration="text")
    assert not _batch_needs_images(batch, samples=[], declared_media=False)


def test_missing_sidecar_is_not_a_text_declaration():
    owner = SimpleNamespace(_media_processor=None, _media_cas_root=None)
    batch = Batch(
        {
            "media_sidecar": [None],
            "media_modality": ["image"],
            "media_prompt_ids_sha256": [None],
            "prompt_token_ids": [[1, 2, 3]],
            "prompt_ids": ["task-17"],
        }
    )
    with pytest.raises(TrainerRefusal) as error:
        trainer_module.RLTrainer._media_kwargs_from_batch(
            owner,
            batch,
            kept_row_indices=[0],
            kept_sequences=torch.zeros(1, 5, dtype=torch.long),
            device="cpu",
        )
    message = str(error.value)
    assert "media_sidecar" in message
    assert "task-17" in message
    assert "batch row 0" in message

    batch.columns["media_modality"] = ["text"]
    batch.columns["media_prompt_ids_sha256"] = [prompt_ids_digest([1, 2, 3])]
    result = trainer_module.RLTrainer._media_kwargs_from_batch(
        owner,
        batch,
        kept_row_indices=[0],
        kept_sequences=torch.zeros(1, 5, dtype=torch.long),
        device="cpu",
    )
    assert result.image_counts == (0,)


def test_text_only_fast_path_and_legacy_dict_are_unchanged():
    owner = SimpleNamespace()
    batch = Batch({"prompt_token_ids": [[1, 2]]})
    rng = torch.random.get_rng_state().clone()
    result = trainer_module.RLTrainer._media_kwargs_from_batch(
        owner,
        batch,
        kept_row_indices=[0],
        kept_sequences=torch.zeros(1, 4, dtype=torch.long),
        device="cpu",
    )
    assert result == {}
    assert type(result) is dict
    assert torch.equal(rng, torch.random.get_rng_state())

    legacy = {
        "mm_token_type_ids": torch.tensor([[1, 2], [3, 4]]),
        "pixel_values": torch.arange(12).reshape(6, 2),
        "image_grid_thw": torch.tensor([[1, 1, 2], [1, 2, 2]]),
    }
    expanded = _expand_modality_kwargs_for_group(
        legacy, group=2, kept_indices=torch.tensor([0, 1, 2, 3])
    )
    assert torch.equal(expanded["mm_token_type_ids"][0], legacy["mm_token_type_ids"][0])
    assert torch.equal(expanded["mm_token_type_ids"][3], legacy["mm_token_type_ids"][1])
    narrowed = _narrow_modality_kwargs_by_row(expanded, start=2, end=4)
    # Expanded rows 2 and 3 are both copies of source row 1 (patches 2:6).
    source_one = legacy["pixel_values"][2:6]
    assert torch.equal(narrowed["pixel_values"], torch.cat([source_one, source_one]))


def test_old_current_reference_receive_identical_row_local_media():
    base = collate_two_rows()
    expanded = _expand_modality_kwargs_for_group(
        base, group=2, kept_indices=torch.tensor([0, 1, 2, 3])
    )
    media = _narrow_modality_kwargs_by_row(expanded, start=2, end=3)

    calls = []

    def forward(leg, **kwargs):
        calls.append((leg, kwargs))
        return torch.tensor(0.0)

    # This is the calling convention used by _priced_tail: one narrowed media
    # dict is merged into the common forward kwargs for all three legs.
    common = {"input_ids": torch.zeros(1, 7, dtype=torch.long), **media}
    forward("old", **common)
    forward("current", **common)
    forward("reference", **common)

    reference_kwargs = calls[0][1]
    for leg, kwargs in calls[1:]:
        assert kwargs.keys() == reference_kwargs.keys(), leg
        for key in reference_kwargs:
            left, right = kwargs[key], reference_kwargs[key]
            assert left.shape == right.shape
            assert left.dtype == right.dtype
            assert left.device == right.device
            assert torch.equal(left, right), (leg, key)
            assert digest(left) == digest(right)

    # The selected expanded row is source row 1 (blue), never source row 0.
    assert torch.equal(media["mm_token_type_ids"][0], base["mm_token_type_ids"][1])
    assert digest(media["pixel_values"]) == digest(base["pixel_values"][2:5])
