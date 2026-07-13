from __future__ import annotations

import torch
from PIL import Image
from diffusers import StableDiffusionInpaintPipeline
from pathlib import Path

from config import Config
from utils.image_utils import composite_with_mask, random_mask


ATTR_MAP = {
    "gender": "gender",
    "age": "age",
    "hair_color": "hair",
    "hair_length": "hair",
    "hair_style": "hairstyle",
    "eye_color": "eyes",
    "facial_expression": "expression",
    "outfit_top": "wearing",
    "outfit_bottom": "wearing",
    "outfit_footwear": "shoes",
    "accessories": "accessories",
    "distinctive_marks": "features",
}


def clean(val: str) -> str:
    val = val.strip().rstrip(".,!?;:")
    if val.lower().startswith(("the character ", "the character's ", "the image shows ", "yes, ", "yes ")):
        # extract the actual description
        for prefix in ["the character has ", "the character is ", "the character's ", "the image shows ", "yes, the character has ", "yes, the character is ", "yes "]:
            if val.lower().startswith(prefix):
                val = val[len(prefix):].strip().rstrip(".,!?;:")
                break
    return val


class CharacterBlender:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.device = "cpu"
        self.pipe = None
        self.dtype = torch.float32
        self.history_dir = Path("output_blends")
        self.history_dir.mkdir(parents=True, exist_ok=True)

    def load(self):
        if torch.cuda.is_available():
            self.device = "cuda"
        print(f"Loading SD inpainting on {self.device}...", flush=True)
        self.pipe = StableDiffusionInpaintPipeline.from_pretrained(
            self.cfg.sd_model_id,
            torch_dtype=self.dtype,
            safety_checker=None,
            requires_safety_checker=False,
        ).to(self.device)
        print("SD ready.", flush=True)

    def build_prompt(self, all_names, all_results, selections):
        used = set()
        parts = []
        for attr in self.cfg.attributes:
            aid = attr["id"]
            key = ATTR_MAP.get(aid)
            if key in used:
                continue
            char_idx = int(selections.get(aid, "0"))
            if char_idx >= len(all_results):
                char_idx = 0
            val = clean(all_results[char_idx].get(aid, ""))
            if val and val.lower() not in ("unknown", "none", "", "error"):
                parts.append(val)
                used.add(key)

        prompt = "a character, " + ", ".join(parts)
        prompt = prompt[:200]  # keep under 77 tokens
        neg = "ugly, deformed, bad anatomy, extra limbs, blurry, low quality"
        return prompt, neg

    def generate(self, main_image: Image.Image, prompt, negative_prompt="", seed=None):
        generator = None
        if seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(seed)

        w, h = self.cfg.sd_width, self.cfg.sd_height
        main_resized = main_image.resize((w, h), Image.LANCZOS)
        mask = random_mask((w, h), density=0.35)

        result = self.pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            image=main_resized,
            mask_image=mask,
            num_inference_steps=self.cfg.sd_steps,
            guidance_scale=self.cfg.sd_guidance,
            strength=0.4,
            generator=generator,
            width=w,
            height=h,
        ).images[0]

        return composite_with_mask(main_resized, result, mask)

    def save_result(self, image: Image.Image, prompt: str):
        from datetime import datetime
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = str(self.history_dir / f"blend_{ts}.png")
        image.save(path)
        # save prompt too
        with open(self.history_dir / f"blend_{ts}.txt", "w") as f:
            f.write(prompt)
        return path
