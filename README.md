# Character Analyzer & Blender

AI-powered character image analysis and blending tool. Uses Vision Language Models (local or OpenAI) for attribute analysis and Stable Diffusion for character blending.

## Quick Start

```bash
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:7862 in browser.

## Features

- **Analyze** — VLM analysis of character images across 14 attributes (gender, age, hair, eyes, clothing, etc.)
- **Blend** — Select attributes from different images and SD-inpaint a hybrid character
- **Batch** — Process an entire folder of images at once
- **Sessions** — SQLite-backed session save/restore with embedded images (no temp file dependency)
- **Export** — CSV/JSON export of analysis results
- **Caching** — Image hash-based cache avoids re-analyzing the same image
- **OpenAI** — Optional OpenAI Vision API backend (GPT-4o-mini)
- **Model switch** — Change VLM models at runtime without restart

## Architecture

```
app.py          — Gradio UI (5 tabs: Analyze, Blend, History, Sessions, Batch)
analyzer.py     — CharacterAnalyzer (local SmolVLM + OpenAI backend, caching)
blender.py      — CharacterBlender (SD inpainting pipeline)
config.py       — Config dataclass (all tunable parameters)
utils/
  image_utils.py    — Image load/save, random mask generation, compositing
  text_utils.py     — Response cleaning
  openai_backend.py — OpenAI Vision API integration
  logging_utils.py  — Structured logging
tests/              — pytest test suite
```

## Tabs

| Tab | Purpose |
|-----|---------|
| Upload & Analyze | Upload 1 main + up to 3 secondary images, run VLM analysis |
| Blend | Pick attribute sources, tune SD params, generate blended character |
| History | Gallery of past blend results |
| Sessions | Load/save analysis sessions (SQLite) |
| Batch | Analyze all images in a folder |

## Configuration

Edit `config.py` to change defaults:

- `vlm_model_id` — HuggingFace VLM model
- `use_openai` — Set to `True` to use OpenAI Vision API (requires `OPENAI_API_KEY` env var)
- `openai_model` — OpenAI model (gpt-4o-mini, gpt-4o, etc.)
- `sd_model_id` — Stable Diffusion inpainting model
- `sd_strength` / `sd_steps` / `sd_guidance` — SD generation parameters
- `theme` — Gradio theme (soft, monochrome, glass, ocean, default)

## Requirements

- Python 3.10+
- GPU recommended for local VLM/SD inference
- For OpenAI backend: set `OPENAI_API_KEY` environment variable

## Tests

```bash
pytest tests/ -v
```

## Version History

| Version | Changes |
|---------|---------|
| 0.1.x | Critical fixes: requirements.txt, .gitignore |
| 0.2.x | Batch VLM, reloadable sessions, error handling, token truncation, export, refresh sessions |
| 0.3.x | Cache, seed control, progress bar, model selector, ATTR_MAP fix, labels, optimized lookup |
| 0.4.x | Batch folder mode, configurable SD params, cancel button |
| 0.5.x | SQLite persistence, dark theme |
| 0.6.x | Refactor: clean()→utils, logging replaces print |
| 0.7.x | OpenAI Vision API backend |
| 0.8.x | pytest test suite (26 tests) |
| 1.0.0 | Stable release |
