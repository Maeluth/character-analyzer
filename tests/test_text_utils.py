from __future__ import annotations

import pytest
from PIL import Image
import numpy as np

from utils.text_utils import clean_response


@pytest.mark.parametrize("input_val,expected", [
    ("brown", "brown"),
    ("brown.", "brown"),
    ("brown,", "brown"),
    ("  brown  ", "brown"),
    ("The character has blue eyes", "blue eyes"),
    ("the character is tall", "tall"),
    ("the character's hair is long", "hair is long"),
    ("the image shows a forest", "a forest"),
    ("yes, the character has a scar", "a scar"),
    ("yes, the character is smiling", "smiling"),
    ("Yes, red hair", "red hair"),
    ("yes red hair", "red hair"),
    ("", ""),
    ("unknown", "unknown"),
])
def test_clean_response(input_val, expected):
    assert clean_response(input_val) == expected
