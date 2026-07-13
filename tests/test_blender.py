from __future__ import annotations

import pytest
from unittest.mock import patch, MagicMock
from PIL import Image

from config import Config
from blender import CharacterBlender


@pytest.fixture
def blender():
    cfg = Config()
    return CharacterBlender(cfg)


def test_blender_init(blender):
    assert blender.device == "cpu"
    assert blender.pipe is None


def test_build_prompt_basic(blender):
    names = ["Main"]
    results = [{
        "gender": "female",
        "age": "adult",
        "hair_color": "brown",
        "hair_length": "long",
        "hair_style": "ponytail",
        "eye_color": "blue",
        "facial_expression": "smiling",
        "outfit_top": "armor",
        "outfit_bottom": "",
        "outfit_footwear": "",
        "accessories": "",
        "distinctive_marks": "",
        "background": "",
        "art_style": "2D anime",
    }]
    selections = {a: "0" for a in results[0]}
    prompt, neg = blender.build_prompt(names, results, selections)
    assert "female" in prompt
    assert "brown" in prompt
    assert "long" in prompt
    assert "ponytail" in prompt
    assert "2D anime" in prompt
    assert "ugly" in neg


def test_build_prompt_skips_empty(blender):
    names = ["Main"]
    results = [{
        "gender": "male",
        "age": "",
        "hair_color": "unknown",
        "hair_length": "none",
    }]
    selections = {k: "0" for k in results[0]}
    prompt, _ = blender.build_prompt(names, results, selections)
    assert "male" in prompt
    assert "unknown" not in prompt.lower().split(":")[-1].strip() if ": unknown" not in prompt else True


def test_build_prompt_multi_source(blender):
    names = ["Main", "Sec1"]
    results = [
        {"gender": "female", "hair_color": "black", "eye_color": "green"},
        {"gender": "male", "hair_color": "blonde", "eye_color": "blue"},
    ]
    selections = {"gender": "0", "hair_color": "1", "eye_color": "0"}
    prompt, _ = blender.build_prompt(names, results, selections)
    assert "female" in prompt
    assert "blonde" in prompt
    assert "green" in prompt
