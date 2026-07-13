from __future__ import annotations

import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText

from config import Config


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

    def load(self):
        print(f"Loading VLM: {self.cfg.vlm_model_id} on {self.device}...", flush=True)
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
        print("VLM ready.", flush=True)

    def ask(self, image: Image.Image, question: str) -> str:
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

        with torch.no_grad():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.cfg.vlm_max_new_tokens,
                do_sample=False,
            )
        result = self.processor.decode(generated_ids[0], skip_special_tokens=True)
        # Strip the user prompt from the answer
        if "Assistant:" in result:
            result = result.split("Assistant:")[-1].strip()
        elif "assistant" in result:
            result = result.split("assistant")[-1].strip()
        return result

    def analyze_image(self, image: Image.Image) -> dict[str, str]:
        if self.model is None:
            raise RuntimeError("Model not loaded.")
        image = image.convert("RGB")
        results = {}
        for attr in self.cfg.attributes:
            attr_id = attr["id"]
            q = attr["question"]
            try:
                results[attr_id] = self.ask(image, q)
            except Exception as e:
                results[attr_id] = f"[{e}]"
        return results

    def analyze_all(
        self, images: list[Image.Image], names: list[str]
    ) -> tuple[list[str], list[dict[str, str]]]:
        results_list = []
        for idx, (name, img) in enumerate(zip(names, images)):
            print(f"Analyzing: {name} ({idx+1}/{len(images)})", flush=True)
            results_list.append(self.analyze_image(img))
        return names, results_list
