from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Config:
    # hardware
    device: str = "auto"
    dtype: str = "auto"

    # VLM analysis
    vlm_model_id: str = "HuggingFaceTB/SmolVLM-256M-Instruct"
    vlm_max_new_tokens: int = 60

    # SD inpainting for blender
    sd_model_id: str = "runwayml/stable-diffusion-inpainting"
    sd_steps: int = 15
    sd_guidance: float = 7.0
    sd_width: int = 512
    sd_height: int = 512

    attributes: list[dict] = field(default_factory=lambda: [
        {"id": "gender",          "question": "What is this character's gender? (male/female/ambiguous)", "category": "body"},
        {"id": "age",             "question": "What is this character's age group? (child/teen/adult/elder)", "category": "body"},
        {"id": "hair_color",      "question": "What color is this character's hair?", "category": "hair"},
        {"id": "hair_length",     "question": "What is this character's hair length? (short/medium/long/bald)", "category": "hair"},
        {"id": "hair_style",      "question": "Describe the character's hairstyle.", "category": "hair"},
        {"id": "eye_color",       "question": "What color are this character's eyes?", "category": "face"},
        {"id": "facial_expression", "question": "What is this character's facial expression?", "category": "face"},
        {"id": "outfit_top",      "question": "What is this character wearing on top?", "category": "clothing"},
        {"id": "outfit_bottom",   "question": "What is this character wearing on bottom?", "category": "clothing"},
        {"id": "outfit_footwear", "question": "What footwear does this character have?", "category": "clothing"},
        {"id": "accessories",     "question": "What accessories or unique items does this character have?", "category": "clothing"},
        {"id": "distinctive_marks", "question": "Does this character have distinctive marks?", "category": "face"},
        {"id": "background",      "question": "Describe the background in 3 words.", "category": "scene"},
        {"id": "art_style",       "question": "What is the art style? (2D anime, 3D, realistic, etc.)", "category": "style"},
    ])
