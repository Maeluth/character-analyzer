from __future__ import annotations

import base64
import io
import os
import json

from PIL import Image
from openai import OpenAI


def _image_to_b64_url(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{b64}"


def analyze_with_openai(
    image: Image.Image,
    questions: list[dict],
    api_key: str | None = None,
    model: str = "gpt-4o-mini",
    max_tokens: int = 256,
) -> dict[str, str]:
    key = api_key or os.environ.get("OPENAI_API_KEY", "")
    if not key:
        raise ValueError("OpenAI API key not set. Set OPENAI_API_KEY env var or pass api_key.")

    client = OpenAI(api_key=key)
    image_url = _image_to_b64_url(image)

    question_lines = [f"{i + 1}. {q['question']}" for i, q in enumerate(questions)]
    prompt = (
        "Analyze this character image. Answer each question briefly (1-5 words).\n\n"
        + "\n".join(question_lines)
        + "\n\nRespond as a JSON object with question numbers as keys:\n"
        + json.dumps({str(i + 1): "<answer>" for i in range(len(questions))})
    )

    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": image_url}},
                ],
            }
        ],
        max_tokens=max_tokens,
        temperature=0.0,
    )

    content = response.choices[0].message.content or "{}"
    content = content.strip()
    if content.startswith("```"):
        content = content.split("\n", 1)[-1].rsplit("```", 1)[0].strip()

    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        result = {}
        for line in content.split("\n"):
            line = line.strip().strip(",").strip('"')
            if ":" in line:
                key, val = line.split(":", 1)
                result[key.strip().strip('"')] = val.strip().strip('"')
        parsed = result

    results = {}
    for i, q in enumerate(questions):
        num_key = str(i + 1)
        attr_id = q["id"]
        results[attr_id] = str(parsed.get(num_key, parsed.get(attr_id, "")))
    return results
