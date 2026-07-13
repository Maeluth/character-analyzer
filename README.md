# Character Analyzer

AI-powered character analysis tool using HuggingFace Vision Language Models and Gradio web UI.

Upload an image, select attributes (gender, hair color, clothing, etc.), and the AI analyzes the character.

## Quick Start

```bash
pip install -r requirements.txt
python app.py
```

Open http://localhost:7860 in browser.

## Features

- Vision Language Model (VLM) analysis via HuggingFace
- Gradio web interface
- Attribute selection (gender, hair, clothing, expression, etc.)
- Session history with image saving
- Blend mode for comparing multiple analyses

## Requirements

- Python 3.10+
- HuggingFace API token (set via environment variable or config)
- GPU recommended for faster inference
