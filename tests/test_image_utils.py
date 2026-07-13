from __future__ import annotations

import pytest
from PIL import Image
import numpy as np

from utils.image_utils import make_binary_mask, random_mask, composite_with_mask


def test_make_binary_mask():
    arr = np.zeros((64, 64), dtype=np.uint8)
    arr[16:48, 16:48] = 200
    mask = Image.fromarray(arr)
    result = make_binary_mask(mask)
    res_arr = np.array(result)
    assert res_arr.shape == (64, 64)
    assert res_arr.max() == 255
    assert res_arr.min() == 0


def test_random_mask_default():
    mask = random_mask((512, 512))
    assert mask.size == (512, 512)
    arr = np.array(mask)
    assert arr.max() == 255
    assert arr.min() == 0


def test_random_mask_seeded():
    mask1 = random_mask((256, 256), seed=42)
    mask2 = random_mask((256, 256), seed=42)
    arr1 = np.array(mask1)
    arr2 = np.array(mask2)
    assert np.array_equal(arr1, arr2)


def test_random_mask_different_seeds():
    mask1 = random_mask((256, 256), seed=1)
    mask2 = random_mask((256, 256), seed=2)
    arr1 = np.array(mask1)
    arr2 = np.array(mask2)
    assert not np.array_equal(arr1, arr2)


def test_composite_with_mask():
    original = Image.new("RGB", (64, 64), color=(255, 0, 0))
    generated = Image.new("RGB", (64, 64), color=(0, 255, 0))
    mask_arr = np.zeros((64, 64), dtype=np.uint8)
    mask_arr[0:32, 0:32] = 255
    mask = Image.fromarray(mask_arr)
    result = composite_with_mask(original, generated, mask)
    res_arr = np.array(result)
    assert tuple(res_arr[0, 0]) == (0, 255, 0)
    assert tuple(res_arr[63, 63]) == (255, 0, 0)
