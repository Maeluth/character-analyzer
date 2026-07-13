from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Config:
    # hardware
    device: str = "auto"
    dtype: str = "auto"

    # VLM analysis
    vlm_model_id: str = "HuggingFaceTB/SmolVLM-256M-Instruct"
    vlm_max_new_tokens: int = 60
    vlm_batch_size: int = 4
    vlm_batch_max_new_tokens: int = 256

    # OpenAI Vision alternative
    use_openai: bool = False
    openai_model: str = "gpt-4o-mini"
    openai_max_tokens: int = 256

    vlm_model_options: list[str] = field(default_factory=lambda: [
        "HuggingFaceTB/SmolVLM-256M-Instruct",
        "HuggingFaceTB/SmolVLM-500M-Instruct",
        "microsoft/Phi-3-vision-128k-instruct",
    ])

    # SD inpainting for blender
    sd_model_id: str = "runwayml/stable-diffusion-inpainting"
    sd_steps: int = 15
    sd_guidance: float = 7.0
    sd_strength: float = 0.4
    sd_width: int = 512
    sd_height: int = 512

    # UI
    theme: str = "soft"
    theme_options: list[str] = field(default_factory=lambda: ["soft", "monochrome", "glass", "ocean", "default"])

    attributes: list[dict] = field(default_factory=lambda: [
        {"id": "gender",            "label": "Gender",           "question": "What is this character's gender? (male/female/ambiguous)", "category": "body"},
        {"id": "age",               "label": "Age",              "question": "What is this character's age group? (child/teen/adult/elder)", "category": "body"},
        {"id": "hair_color",        "label": "Hair color",       "question": "What color is this character's hair?", "category": "hair"},
        {"id": "hair_length",       "label": "Hair length",      "question": "What is this character's hair length? (short/medium/long/bald)", "category": "hair"},
        {"id": "hair_style",        "label": "Hairstyle",        "question": "Describe the character's hairstyle.", "category": "hair"},
        {"id": "eye_color",         "label": "Eye color",        "question": "What color are this character's eyes?", "category": "face"},
        {"id": "facial_expression", "label": "Expression",       "question": "What is this character's facial expression?", "category": "face"},
        {"id": "outfit_top",        "label": "Top",              "question": "What is this character wearing on top?", "category": "clothing"},
        {"id": "outfit_bottom",     "label": "Bottom",           "question": "What is this character wearing on bottom?", "category": "clothing"},
        {"id": "outfit_footwear",   "label": "Footwear",         "question": "What footwear does this character have?", "category": "clothing"},
        {"id": "accessories",       "label": "Accessories",      "question": "What accessories or unique items does this character have?", "category": "clothing"},
        {"id": "distinctive_marks", "label": "Marks",            "question": "Does this character have distinctive marks?", "category": "face"},
        {"id": "background",        "label": "Background",       "question": "Describe the background in 3 words.", "category": "scene"},
        {"id": "art_style",         "label": "Art style",        "question": "What is the art style? (2D anime, 3D, realistic, etc.)", "category": "style"},
    ])
