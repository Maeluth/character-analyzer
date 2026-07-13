from __future__ import annotations

import pytest
from config import Config


def test_config_defaults():
    cfg = Config()
    assert cfg.vlm_model_id == "HuggingFaceTB/SmolVLM-256M-Instruct"
    assert cfg.vlm_batch_size == 4
    assert cfg.vlm_max_new_tokens == 60
    assert cfg.sd_model_id == "runwayml/stable-diffusion-inpainting"
    assert cfg.sd_strength == 0.4
    assert cfg.theme == "soft"
    assert cfg.use_openai is False
    assert cfg.openai_model == "gpt-4o-mini"


def test_config_attributes():
    cfg = Config()
    assert len(cfg.attributes) == 14
    attr_ids = {a["id"] for a in cfg.attributes}
    assert "gender" in attr_ids
    assert "hair_color" in attr_ids
    assert "art_style" in attr_ids
    for attr in cfg.attributes:
        assert "id" in attr
        assert "label" in attr
        assert "question" in attr
        assert "category" in attr


def test_config_model_options():
    cfg = Config()
    assert len(cfg.vlm_model_options) >= 2
    assert "HuggingFaceTB/SmolVLM-256M-Instruct" in cfg.vlm_model_options
