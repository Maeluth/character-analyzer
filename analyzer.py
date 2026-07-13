from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText

from config import Config
from utils.logging_utils import setup_logging

logger = setup_logging()


def _resolve_device():
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class CharacterAnalyzer:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.device = _resolve_device()
        self.model = None
        self.processor = None
        self.dtype = torch.float32
        self._cache_dir = Path("sessions/cache")
        self._cache_dir.mkdir(parents=True, exist_ok=True)

    def load(self):
        logger.info("Loading VLM: %s on %s...", self.cfg.vlm_model_id, self.device)
        kwargs = {"torch_dtype": self.dtype}
        if self.device == "cpu":
            kwargs["device_map"] = "cpu"
        else:
            kwargs["device_map"] = "auto"
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.cfg.vlm_model_id,
            **kwargs,
        )
        self.model.eval()
        self.processor = AutoProcessor.from_pretrained(self.cfg.vlm_model_id)
        logger.info("VLM ready.")

    def _image_hash(self, image: Image.Image) -> str:
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        return hashlib.sha256(buf.getvalue()).hexdigest()

    def _cache_path(self, img_hash: str) -> Path:
        return self._cache_dir / f"{img_hash}.json"

    def _cache_get(self, img_hash: str) -> dict[str, str] | None:
        path = self._cache_path(img_hash)
        if path.exists():
            with open(path) as f:
                return json.load(f)
        return None

    def _cache_set(self, img_hash: str, results: dict[str, str]):
        with open(self._cache_path(img_hash), "w") as f:
            json.dump(results, f, indent=2)

    def ask(self, image: Image.Image, question: str, max_tokens: int | None = None) -> str:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": question},
                ],
            }
        ]
        prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = self.processor(text=prompt, images=[image], return_tensors="pt").to(self.device)

        max_tokens = max_tokens if max_tokens is not None else self.cfg.vlm_max_new_tokens
        with torch.no_grad():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=False,
            )
        result = self.processor.decode(generated_ids[0], skip_special_tokens=True)
        prompt_text = self.processor.decode(
            self.processor(text=question, return_tensors="pt").input_ids[0],
            skip_special_tokens=True,
        )
        if prompt_text in result:
            result = result.split(prompt_text)[-1].strip()
        if result.lower().startswith("assistant"):
            result = result.split("\n", 1)[-1].strip() if "\n" in result else ""
        return result

    def analyze_image(self, image: Image.Image) -> dict[str, str]:
        image = image.convert("RGB")

        if self.cfg.use_openai:
            return self._analyze_openai(image)

        if self.model is None:
            raise RuntimeError("Model not loaded.")
        return self._analyze_local(image)

    def _analyze_local(self, image: Image.Image) -> dict[str, str]:
        img_hash = self._image_hash(image)
        cached = self._cache_get(img_hash)
        if cached is not None:
            logger.info("Cache hit: %s...", img_hash[:12])
            return cached

        results = {}
        attrs = self.cfg.attributes
        batch_size = self.cfg.vlm_batch_size

        for i in range(0, len(attrs), batch_size):
            batch = attrs[i : i + batch_size]
            questions = [f"{idx + 1}. {a['question']}" for idx, a in enumerate(batch)]
            prompt = (
                "Analyze this character image. Answer each question briefly (1-5 words).\n\n"
                + "\n".join(questions)
                + "\n\nRespond exactly in format:\n1: <answer>\n2: <answer>\n..."
            )
            try:
                response = self.ask(image, prompt, max_tokens=self.cfg.vlm_batch_max_new_tokens)
                for idx, attr in enumerate(batch):
                    attr_id = attr["id"]
                    prefix = f"{idx + 1}:"
                    found = False
                    for line in response.split("\n"):
                        line = line.strip()
                        if line.startswith(prefix):
                            results[attr_id] = line[len(prefix):].strip()
                            found = True
                            break
                    if not found:
                        results[attr_id] = self._ask_single(image, attr)
            except Exception:
                for attr in batch:
                    results[attr["id"]] = self._ask_single(image, attr)

        self._cache_set(img_hash, results)
        return results

    def _analyze_openai(self, image: Image.Image) -> dict[str, str]:
        from utils.openai_backend import analyze_with_openai

        img_hash = self._image_hash(image)
        cached = self._cache_get(img_hash)
        if cached is not None:
            logger.info("Cache hit (OpenAI): %s...", img_hash[:12])
            return cached

        try:
            results = analyze_with_openai(
                image,
                self.cfg.attributes,
                model=self.cfg.openai_model,
                max_tokens=self.cfg.openai_max_tokens,
            )
        except Exception as e:
            logger.error("OpenAI analysis failed: %s", e)
            results = {a["id"]: f"[OpenAI error: {e}]" for a in self.cfg.attributes}

        self._cache_set(img_hash, results)
        return results

    def _ask_single(self, image: Image.Image, attr: dict) -> str:
        try:
            return self.ask(image, attr["question"])
        except Exception as e:
            return f"[{e}]"

    def analyze_all(
        self, images: list[Image.Image], names: list[str], progress=None, should_cancel=None
    ) -> tuple[list[str], list[dict[str, str]]]:
        results_list = []
        total = len(images)
        for idx, (name, img) in enumerate(zip(names, images)):
            if should_cancel is not None and should_cancel():
                logger.info("Cancelled after %d/%d images", idx, total)
                break
            logger.info("Analyzing: %s (%d/%d)", name, idx + 1, total)
            if progress is not None:
                progress((idx + 1) / total, desc=f"Analyzing: {name} ({idx+1}/{total})")
            results_list.append(self.analyze_image(img))
        return names[:len(results_list)], results_list
