# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""nvidia/GR00T-H-N1.7 loads as a fine-tune base on the pinned Isaac-GR00T (NVBug 7203814).

third_party/gr00t_n17_gr00t_h_base.patch, applied by third_party/setup.sh, ports two
things from NVIDIA-Medtech/GR00T-H d8369db7: the per-embodiment state-dropout buffer that
GR00T-H's weights carry, and the aspect-preserving image resize its processor config
selects. It also makes the processor skip the pretrained embodiment configs this version
cannot read. Without it the checkpoint stops at the buffer or the processor. These tests
run on CPU against the hub's config.json, weight index and processor settings
(fixtures/gr00t_h_n1d7_hub.json), without downloading weights.
"""

from __future__ import annotations

import collections
import json
import re
import warnings
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from accelerate import init_empty_weights
from gr00t.configs.model.gr00t_n1d7 import Gr00tN1d7Config
from gr00t.model.gr00t_n1d7 import processing_gr00t_n1d7
from gr00t.model.gr00t_n1d7.gr00t_n1d7 import Gr00tN1d7ActionHead
from PIL import Image
from transformers.feature_extraction_utils import BatchFeature

HUB = json.loads((Path(__file__).parent / "fixtures" / "gr00t_h_n1d7_hub.json").read_text())
GR00T_H = "nvidia/GR00T-H-N1.7"
BASE = "nvidia/GR00T-N1.7-3B"
NEW_EMBODIMENT = processing_gr00t_n1d7.EMBODIMENT_TAG_TO_PROJECTOR_INDEX["new_embodiment"]


def _config(repo: str, tmp_path: Path) -> Gr00tN1d7Config:
    """Load the hub config.json the way AutoModel.from_pretrained does."""
    directory = tmp_path / repo.replace("/", "--")
    directory.mkdir()
    (directory / "config.json").write_text(json.dumps(HUB[repo]["config"]))
    return Gr00tN1d7Config.from_pretrained(directory)


def _folded_keys(module: torch.nn.Module) -> dict[str, int]:
    keys = (f"action_head.{name}" for name in module.state_dict())
    return dict(collections.Counter(re.sub(r"\.\d+(?=\.|$)", ".#", key) for key in keys))


@pytest.mark.parametrize("repo", [GR00T_H, BASE])
def test_action_head_has_exactly_the_checkpoints_keys(repo: str, tmp_path: Path) -> None:
    # The checkpoint loader raises on any missing or unexpected key. GR00T-H carries
    # action_head.dropout_prob_by_embodiment and drops the base's vl_self_attention.
    with init_empty_weights():
        head = Gr00tN1d7ActionHead(_config(repo, tmp_path))
    assert _folded_keys(head) == HUB[repo]["action_head_keys"]


def test_only_gr00t_h_registers_the_dropout_buffer(tmp_path: Path) -> None:
    with init_empty_weights():
        gr00t_h = Gr00tN1d7ActionHead(_config(GR00T_H, tmp_path))
        base = Gr00tN1d7ActionHead(_config(BASE, tmp_path))
    assert gr00t_h.dropout_prob_by_embodiment.shape == (32,)
    assert not hasattr(base, "dropout_prob_by_embodiment")
    # The patch does not move the horizon: model and processor both follow the checkpoint.
    assert (gr00t_h.action_horizon, base.action_horizon) == (50, 40)


def test_gr00t_h_never_drops_the_new_embodiment_state(tmp_path: Path) -> None:
    # Every tag GR00T-H drops state for is an Open-H robot; the catheter trains as new_embodiment.
    # The patched head built from GR00T-H's config leaves the catheter's slot at 0. The Open-H
    # tags are unknown to the pinned tag table, so their values (slots 3-5, 11, 12, 14-18, 23 and
    # 25-27) come from the checkpoint's buffer when the weights load, not from the config.
    dropped = HUB[GR00T_H]["config"]["state_dropout_prob_per_embodiment"]
    assert "new_embodiment" not in dropped
    with init_empty_weights():
        head = Gr00tN1d7ActionHead(_config(GR00T_H, tmp_path))
    assert float(head.dropout_prob_by_embodiment[NEW_EMBODIMENT]) == 0.0
    assert "dropout_prob_by_embodiment" in head.state_dict()


def _tiny_config(per_embodiment: dict[str, float] | None) -> Gr00tN1d7Config:
    return Gr00tN1d7Config(
        max_state_dim=4,
        max_action_dim=4,
        action_horizon=3,
        hidden_size=8,
        input_embedding_dim=8,
        backbone_embedding_dim=8,
        max_seq_len=16,
        diffusion_model_cfg={
            "positional_embeddings": None,
            "num_layers": 2,
            "num_attention_heads": 2,
            "attention_head_dim": 4,
            "norm_type": "ada_norm",
            "dropout": 0.0,
            "final_dropout": True,
            "output_dim": 8,
            "interleave_self_attention": True,
        },
        vl_self_attention_cfg=None,
        state_dropout_prob=0.0,
        state_dropout_prob_per_embodiment=per_embodiment,
    )


def test_buffer_maps_tags_to_their_projector_slots() -> None:
    head = Gr00tN1d7ActionHead(_tiny_config({"libero_sim": 1.0, "simpler_env_google": 0.5, "not_a_tag": 1.0}))
    expected = torch.zeros(32)
    expected[processing_gr00t_n1d7.EMBODIMENT_TAG_TO_PROJECTOR_INDEX["libero_sim"]] = 1.0
    expected[processing_gr00t_n1d7.EMBODIMENT_TAG_TO_PROJECTOR_INDEX["simpler_env_google"]] = 0.5
    assert torch.equal(head.dropout_prob_by_embodiment, expected)


def test_inference_zeroes_state_only_for_fully_dropped_embodiments() -> None:
    torch.manual_seed(0)
    head = Gr00tN1d7ActionHead(_tiny_config({"libero_sim": 1.0})).eval()
    libero = processing_gr00t_n1d7.EMBODIMENT_TAG_TO_PROJECTOR_INDEX["libero_sim"]
    state = torch.randn(2, 1, 4)
    backbone = BatchFeature(
        data={"backbone_features": torch.randn(2, 5, 8), "backbone_attention_mask": torch.ones(2, 5, dtype=torch.bool)}
    )
    embodiment = torch.tensor([NEW_EMBODIMENT, libero])
    features = head._encode_features(backbone, BatchFeature(data={"state": state, "embodiment_id": embodiment}))

    expected_kept = head.state_encoder(state[:1], embodiment[:1])
    expected_zeroed = head.state_encoder(torch.zeros_like(state[1:]), embodiment[1:])
    torch.testing.assert_close(features.state_features[:1], expected_kept)
    torch.testing.assert_close(features.state_features[1:], expected_zeroed)


def _write_processor_checkpoint(directory: Path, modality_configs: dict, statistics: dict) -> None:
    directory.mkdir()
    kwargs = {
        "modality_configs": modality_configs,
        "max_action_horizon": 50,
        "max_state_dim": 132,
        "max_action_dim": 132,
        "image_target_size": [256, 256],
        "image_crop_size": [230, 230],
        "shortest_image_edge": 256,
        "crop_fraction": 0.95,
    }
    (directory / "processor_config.json").write_text(
        json.dumps({"processor_class": "Gr00tN1d7Processor", "processor_kwargs": kwargs})
    )
    (directory / "statistics.json").write_text(json.dumps(statistics))
    (directory / "embodiment_id.json").write_text(json.dumps({"new_embodiment": NEW_EMBODIMENT, "cmr_versius": 4}))


def test_processor_skips_open_h_embodiments_it_cannot_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # GR00T-H's processor_config.json describes its Open-H robots with min_max_embedding_keys
    # and pass_through_keys, which the pinned ModalityConfig rejects with a TypeError.
    monkeypatch.setattr(
        processing_gr00t_n1d7, "build_processor", lambda *_: SimpleNamespace(tokenizer=SimpleNamespace())
    )
    readable = {
        "state": {"delta_indices": [0], "modality_keys": ["catheter"]},
        "action": {"delta_indices": [0, 1], "modality_keys": ["catheter"]},
    }
    stats = {"min": [0.0], "max": [1.0], "q01": [0.0], "q99": [1.0], "mean": [0.5], "std": [0.1]}
    checkpoint = tmp_path / "gr00t_h"
    _write_processor_checkpoint(
        checkpoint,
        {"libero_sim": readable, **HUB[GR00T_H]["open_h_modality_config"]},
        {
            "libero_sim": {"state": {"catheter": stats}, "action": {"catheter": stats}},
            "cmr_versius": {"state": {}, "action": {}},
        },
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        processor = processing_gr00t_n1d7.Gr00tN1d7Processor.from_pretrained(checkpoint)

    assert sorted(processor.modality_configs) == ["libero_sim"]
    assert sorted(processor.state_action_processor.statistics) == ["libero_sim"]
    assert any("cannot read: ['cmr_versius']" in str(warning.message) for warning in caught)


def _gr00t_h_processor_checkpoint(directory: Path, modality_configs: dict) -> Path:
    """A checkpoint with GR00T-H's own processor_kwargs and the given embodiment configs."""
    directory.mkdir()
    kwargs = {**HUB[GR00T_H]["processor_kwargs"], "modality_configs": modality_configs}
    (directory / "processor_config.json").write_text(
        json.dumps({"processor_class": "Gr00tN1d7Processor", "processor_kwargs": kwargs})
    )
    (directory / "statistics.json").write_text(
        json.dumps({tag: {"state": {}, "action": {}} for tag in modality_configs})
    )
    (directory / "embodiment_id.json").write_text(json.dumps({"new_embodiment": NEW_EMBODIMENT, "cmr_versius": 4}))
    return directory


def _trainer_overrides() -> dict:
    """What Gr00tN1d7Pipeline._create_dataset passes for the catheter (setup.py, start_from_checkpoint)."""
    from i4h_tasks.gr00t_n17.config_catheter import CATHETER_CONFIG

    model = Gr00tN1d7Config()
    return {
        "modality_configs": {"new_embodiment": CATHETER_CONFIG},
        "max_action_horizon": model.action_horizon,
        "image_target_size": model.image_target_size,
        "image_crop_size": model.image_crop_size,
        "use_albumentations": model.use_albumentations_transforms,
        "shortest_image_edge": model.shortest_image_edge,
        "crop_fraction": model.crop_fraction,
    }


@pytest.fixture
def no_backbone_processor(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        processing_gr00t_n1d7, "build_processor", lambda *_: SimpleNamespace(tokenizer=SimpleNamespace())
    )


@pytest.mark.usefixtures("no_backbone_processor")
def test_trainer_overrides_leave_gr00t_h_horizon_and_images_and_keep_only_the_catheter(tmp_path: Path) -> None:
    # The pinned from_pretrained ignores max_action_horizon and the image overrides, so the
    # processor keeps GR00T-H's 50 steps, as the model keeps config.json's 50. A pin that starts
    # honouring the override would load a 40-step processor against a 50-step model.
    overrides = _trainer_overrides()
    assert overrides["max_action_horizon"] == 40
    checkpoint = _gr00t_h_processor_checkpoint(tmp_path / "gr00t_h", HUB[GR00T_H]["open_h_modality_config"])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        processor = processing_gr00t_n1d7.Gr00tN1d7Processor.from_pretrained(checkpoint, **overrides)

    assert processor.max_action_horizon == HUB[GR00T_H]["config"]["action_horizon"] == 50
    assert sorted(processor.modality_configs) == ["new_embodiment"]
    assert not processor.use_albumentations
    assert list(processor.image_target_size) == [236, 414]
    assert list(processor.image_crop_size) == [224, 392]


@pytest.mark.usefixtures("no_backbone_processor")
def test_processor_refuses_an_unreadable_new_embodiment(tmp_path: Path) -> None:
    # A catheter checkpoint written by upstream GR00T-H code carries pass_through_keys in its
    # new_embodiment config too; dropping it would only fail later with an unrelated KeyError.
    checkpoint = _gr00t_h_processor_checkpoint(
        tmp_path / "upstream_catheter", {"new_embodiment": HUB[GR00T_H]["open_h_modality_config"]["cmr_versius"]}
    )
    with pytest.raises(TypeError, match="min_max_embedding_keys|pass_through_keys"):
        processing_gr00t_n1d7.Gr00tN1d7Processor.from_pretrained(checkpoint)


def _square_frame() -> torch.Tensor:
    """A (B=1, T*V=1, C, H, W) uint8 frame, square like the fluoroscopy camera, with a centred square."""
    frame = torch.zeros(1, 1, 3, 512, 512, dtype=torch.uint8)
    frame[..., 192:320, 192:320] = 255
    return frame


@pytest.mark.usefixtures("no_backbone_processor")
def test_gr00t_h_images_keep_their_aspect_ratio(tmp_path: Path) -> None:
    # GR00T-H's processor uses the torchvision transforms (use_albumentations false). The patch
    # ports GR00T-H's ResizeWithPadding there: pad to 236 x 414 keeping the aspect ratio, then
    # crop 224 x 392. Unpatched, a square frame is letterboxed, then stretched to 236 x 414.
    checkpoint = _gr00t_h_processor_checkpoint(tmp_path / "gr00t_h", HUB[GR00T_H]["open_h_modality_config"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        processor = processing_gr00t_n1d7.Gr00tN1d7Processor.from_pretrained(checkpoint, **_trainer_overrides())

    image = processor.eval_image_transform(_square_frame())
    assert tuple(image.shape) == (1, 1, 3, 224, 392)
    rows, cols = torch.nonzero(image[0, 0, 0] > 127, as_tuple=True)
    height, width = int(rows.max() - rows.min()) + 1, int(cols.max() - cols.min()) + 1
    assert abs(height - width) <= 1, (height, width)
    # The sides are padding, not stretched picture.
    assert int(image[..., :, :70].max()) == 0 and int(image[..., :, -70:].max()) == 0

    torch.manual_seed(0)
    assert tuple(processor.train_image_transform(_square_frame()).shape) == (1, 1, 3, 224, 392)


@pytest.mark.usefixtures("no_backbone_processor")
def test_base_processor_is_unchanged_by_the_patch(tmp_path: Path) -> None:
    # The default base, nvidia/GR00T-N1.7-3B, selects albumentations and 40-step chunks in its
    # hub processor_config.json. Loaded the way the trainer loads it, nothing is skipped, no
    # warning is raised, and a square frame stays square at 256 x 256: the ported torchvision
    # resize and the embodiment skip do not reach the default path.
    kwargs = HUB[BASE]["processor_kwargs"]
    assert kwargs["use_albumentations"] is True
    assert kwargs["max_action_horizon"] == HUB[BASE]["config"]["action_horizon"] == 40
    directory = tmp_path / "base"
    directory.mkdir()
    (directory / "processor_config.json").write_text(
        json.dumps({"processor_class": "Gr00tN1d7Processor", "processor_kwargs": kwargs})
    )
    tags = sorted(kwargs["modality_configs"])
    stats = {"min": [0.0], "max": [1.0], "q01": [0.0], "q99": [1.0], "mean": [0.5], "std": [0.1]}
    statistics = {}
    for tag in tags:
        action = kwargs["modality_configs"][tag]["action"]
        relative = [
            key
            for key, config in zip(action["modality_keys"], action.get("action_configs") or [])
            if (config or {}).get("rep") == "RELATIVE"
        ]
        statistics[tag] = {
            "state": {key: stats for key in kwargs["modality_configs"][tag]["state"]["modality_keys"]},
            "action": {key: stats for key in action["modality_keys"]},
            "relative_action": {key: stats for key in relative},
        }
    (directory / "statistics.json").write_text(json.dumps(statistics))
    (directory / "embodiment_id.json").write_text(
        json.dumps({tag: processing_gr00t_n1d7.EMBODIMENT_TAG_TO_PROJECTOR_INDEX[tag] for tag in tags})
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        processor = processing_gr00t_n1d7.Gr00tN1d7Processor.from_pretrained(directory, **_trainer_overrides())

    assert not [w for w in caught if "skipped" in str(w.message)]
    assert sorted(processor.modality_configs) == sorted([*tags, "new_embodiment"])
    assert processor.use_albumentations
    assert processor.max_action_horizon == 40
    # The albumentations path takes PIL images, as the inference server passes them.
    frame = Image.fromarray(_square_frame()[0, 0].permute(1, 2, 0).numpy())
    (image,), _ = processing_gr00t_n1d7.apply_with_replay(processor.eval_image_transform, [frame])
    assert tuple(image.shape) == (3, 256, 256)
    rows, cols = torch.nonzero(image[0] > 127, as_tuple=True)
    height, width = int(rows.max() - rows.min()) + 1, int(cols.max() - cols.min()) + 1
    assert abs(height - width) <= 1, (height, width)


@pytest.mark.usefixtures("no_backbone_processor")
def test_processor_does_not_hide_an_unrelated_type_error(tmp_path: Path, monkeypatch) -> None:
    # Only the GR00T-H fields may make an embodiment skippable; any other TypeError is a bug to surface.
    checkpoint = _gr00t_h_processor_checkpoint(tmp_path / "ckpt", {})

    def broken(_configs):
        raise TypeError("unrelated bug")

    monkeypatch.setattr(processing_gr00t_n1d7, "parse_modality_configs", broken)
    with pytest.raises(TypeError, match="unrelated bug"):
        processing_gr00t_n1d7.Gr00tN1d7Processor.from_pretrained(checkpoint)
