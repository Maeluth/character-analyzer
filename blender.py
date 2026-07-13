from __future__ import annotations

import torch
from PIL import Image
from diffusers import StableDiffusionInpaintPipeline
from pathlib import Path

from config import Config
from utils.image_utils import composite_with_mask, random_mask
from utils.text_utils import clean_response
from utils.logging_utils import setup_logging

logger = setup_logging()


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
        logger.info("Loading SD inpainting on %s...", self.device)
        self.pipe = StableDiffusionInpaintPipeline.from_pretrained(
            self.cfg.sd_model_id,
            torch_dtype=self.dtype,
            safety_checker=None,
            requires_safety_checker=False,
        ).to(self.device)
        logger.info("SD ready.")

    def _truncate_prompt(self, prompt: str, max_tokens: int = 75) -> str:
        if self.pipe is not None and hasattr(self.pipe, "tokenizer"):
            tokens = self.pipe.tokenizer.encode(prompt)
            if len(tokens) <= max_tokens:
                return prompt
            truncated = self.pipe.tokenizer.decode(
                tokens[:max_tokens], skip_special_tokens=True, clean_up_tokenization_spaces=True
            )
            return truncated.rsplit(",", 1)[0].strip().rstrip(",")
        if len(prompt) <= 200:
            return prompt
        cut = prompt[:200].rsplit(" ", 1)[0].rsplit(",", 1)[0]
        return cut.strip().rstrip(",")

    def build_prompt(self, all_names, all_results, selections):
        used = set()
        parts = []
        for attr in self.cfg.attributes:
            aid = attr["id"]
            if aid in used:
                continue
            char_idx = int(selections.get(aid, "0"))
            if char_idx >= len(all_results):
                char_idx = 0
            val = clean_response(all_results[char_idx].get(aid, ""))
            if val and val.lower() not in ("unknown", "none", "", "error"):
                category = ATTR_MAP.get(aid, aid)
                parts.append(f"{category}: {val}")
                used.add(aid)

        prompt = "a character, " + ", ".join(parts)
        prompt = self._truncate_prompt(prompt)
        neg = "ugly, deformed, bad anatomy, extra limbs, blurry, low quality"
        return prompt, neg

    def generate(self, main_image: Image.Image, prompt, negative_prompt="", seed=None, strength=None, steps=None, guidance=None):
        generator = None
        if seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(seed)

        w, h = self.cfg.sd_width, self.cfg.sd_height
        main_resized = main_image.resize((w, h), Image.LANCZOS)
        mask = random_mask((w, h), density=0.35, seed=seed)

        result = self.pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            image=main_resized,
            mask_image=mask,
            num_inference_steps=steps if steps is not None else self.cfg.sd_steps,
            guidance_scale=guidance if guidance is not None else self.cfg.sd_guidance,
            strength=strength if strength is not None else self.cfg.sd_strength,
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
