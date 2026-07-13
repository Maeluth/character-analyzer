from __future__ import annotations

import base64
import io
import json
import sqlite3
import pandas as pd
from pathlib import Path
from datetime import datetime

import gradio as gr
from PIL import Image

from config import Config
from analyzer import CharacterAnalyzer
from blender import CharacterBlender
from utils.logging_utils import setup_logging

logger = setup_logging()


cfg = Config()
analyzer = CharacterAnalyzer(cfg)
blender = CharacterBlender(cfg)

_all_names: list[str] = []
_all_results: list[dict[str, str]] = []
_all_pils: list[Image.Image] = []
_main_pil: Image.Image | None = None
_cancel_flag: bool = False

SESSION_DIR = Path("sessions")
SESSION_DIR.mkdir(exist_ok=True)
DB_PATH = SESSION_DIR / "sessions.db"


def _init_db():
    with sqlite3.connect(str(DB_PATH)) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                timestamp TEXT NOT NULL,
                names TEXT NOT NULL,
                results TEXT NOT NULL,
                images TEXT NOT NULL
            )
        """)
        conn.commit()


_init_db()


def _load_models():
    analyzer.load()
    blender.load()


def _attr_label(aid: str) -> str:
    for a in cfg.attributes:
        if a["id"] == aid:
            return a.get("label", aid.replace("_", " ").title())
    return aid


def _attr_by_label(label: str) -> dict | None:
    for a in cfg.attributes:
        if a.get("label", "") == label:
            return a
    return None


def _pil_to_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _b64_to_pil(b64: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")


def _save_session(names, results, images):
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    session_id = f"session_{ts}"
    with sqlite3.connect(str(DB_PATH)) as conn:
        conn.execute(
            "INSERT INTO sessions (id, timestamp, names, results, images) VALUES (?, ?, ?, ?, ?)",
            (
                session_id,
                ts,
                json.dumps(names),
                json.dumps(results),
                json.dumps([_pil_to_b64(img) for img in images]),
            ),
        )
        conn.commit()
    return session_id


def _load_session(session_ref: str) -> dict | None:
    if session_ref.endswith(".json"):
        try:
            with open(session_ref) as f:
                return json.load(f)
        except Exception:
            return None

    try:
        with sqlite3.connect(str(DB_PATH)) as conn:
            row = conn.execute(
                "SELECT names, results, images FROM sessions WHERE id = ?",
                (session_ref,),
            ).fetchone()
        if row is None:
            return None
        return {
            "names": json.loads(row[0]),
            "results": json.loads(row[1]),
            "images": json.loads(row[2]),
            "db_id": session_ref,
        }
    except Exception:
        return None


def _list_sessions() -> list[str]:
    items = []
    try:
        with sqlite3.connect(str(DB_PATH)) as conn:
            rows = conn.execute(
                "SELECT id FROM sessions ORDER BY timestamp DESC"
            ).fetchall()
        items.extend(row[0] for row in rows)
    except Exception:
        pass
    for p in sorted(SESSION_DIR.glob("session_*.json"), reverse=True):
        if str(p) not in items:
            items.append(str(p))
    if not items:
        return ["No sessions yet"]
    return items


def _delete_session(session_ref: str):
    if session_ref.endswith(".json"):
        try:
            Path(session_ref).unlink()
        except Exception:
            pass
    else:
        try:
            with sqlite3.connect(str(DB_PATH)) as conn:
                conn.execute("DELETE FROM sessions WHERE id = ?", (session_ref,))
                conn.commit()
        except Exception:
            pass


def on_analyze(main_path, sec1, sec2, sec3, progress=gr.Progress()):
    global _all_names, _all_results, _main_pil, _all_pils
    if main_path is None:
        return pd.DataFrame(), "Upload main image!", pd.DataFrame(), [], ""

    _main_pil = Image.open(main_path).convert("RGB")
    images = [_main_pil]
    names = ["Main"]
    for s in [sec1, sec2, sec3]:
        if s is not None:
            images.append(Image.open(s).convert("RGB"))
            names.append(f"Sec{len(names)}")

    progress(0, desc="Analyzing characters...")
    global _cancel_flag
    _cancel_flag = False
    _all_names, _all_results = analyzer.analyze_all(images, names, progress=progress, should_cancel=lambda: _cancel_flag)
    _all_pils = images

    rows = []
    for attr in cfg.attributes:
        row = {"Attribute": _attr_label(attr["id"])}
        for name, res in zip(names, _all_results):
            row[name] = res.get(attr["id"], "")
        rows.append(row)
    df = pd.DataFrame(rows)

    sel_rows = []
    for attr in cfg.attributes:
        sel_rows.append({
            "Attribute": _attr_label(attr["id"]),
            "Source": "Main",
        })
    sel_df = pd.DataFrame(sel_rows)

    session_path = _save_session(names, _all_results, images)

    return df, f"Analyzed {len(names)} characters!", sel_df, _get_history(), session_path


def on_generate(sel_df: pd.DataFrame, strength, steps, guidance, seed_val, neg_prompt):
    global _all_names, _all_results, _main_pil
    if not _all_names or _main_pil is None:
        return None, "Analyze first!", [], ""

    name_lower = {n.lower(): str(i) for i, n in enumerate(_all_names)}
    selections = {}
    for _, row in sel_df.iterrows():
        attr_label = str(row["Attribute"]).strip()
        source = str(row["Source"]).strip()
        attr = _attr_by_label(attr_label)
        if attr is None:
            continue
        selections[attr["id"]] = name_lower.get(source.lower(), "0")

    prompt, neg = blender.build_prompt(_all_names, _all_results, selections)
    neg = neg_prompt if neg_prompt.strip() else neg
    seed = int(seed_val) if seed_val >= 0 else None
    logger.info("Prompt: %s", prompt)

    try:
        result = blender.generate(_main_pil, prompt, neg, seed=seed, strength=strength, steps=int(steps), guidance=guidance)
    except Exception as e:
        return None, f"Generation failed: {e}", _get_history(), ""

    try:
        save_path = blender.save_result(result, prompt)
    except Exception as e:
        return result, f"Saved image but failed to write file: {e}", _get_history(), ""

    return result, f"Done! Prompt: {prompt[:150]}...", _get_history(), save_path


def on_load_session(session_ref: str):
    global _all_names, _all_results, _main_pil, _all_pils
    if not session_ref or session_ref == "No sessions yet":
        return None, "Select a session", pd.DataFrame(), pd.DataFrame()

    data = _load_session(session_ref)
    if data is None:
        return None, "Failed to load session", pd.DataFrame(), pd.DataFrame()

    _all_names = data["names"]
    _all_results = data["results"]

    if "images" in data:
        _all_pils = [_b64_to_pil(b64) for b64 in data["images"]]
        _main_pil = _all_pils[0]
    elif "main_path" in data:
        _main_pil = Image.open(data["main_path"]).convert("RGB")
        _all_pils = [_main_pil]
    else:
        return None, "Session has no images", pd.DataFrame(), pd.DataFrame()

    rows = []
    for attr in cfg.attributes:
        row = {"Attribute": _attr_label(attr["id"])}
        for name, res in zip(_all_names, _all_results):
            row[name] = res.get(attr["id"], "")
        rows.append(row)
    df = pd.DataFrame(rows)

    sel_rows = []
    for attr in cfg.attributes:
        sel_rows.append({"Attribute": _attr_label(attr["id"]), "Source": "Main"})
    sel_df = pd.DataFrame(sel_rows)

    label = data.get("db_id", Path(session_ref).stem)
    return _main_pil, f"Loaded: {label}", df, sel_df


def _get_history():
    items = []
    for p in sorted(blender.history_dir.glob("*.png"), reverse=True)[:20]:
        txt = p.with_suffix(".txt")
        label = p.stem
        if txt.exists():
            label = txt.read_text().strip()[:50] + "..."
        items.append((str(p), label))
    return items


def on_export_csv():
    global _all_names, _all_results
    if not _all_names:
        return None
    path = SESSION_DIR / "export.csv"
    rows = []
    for attr in cfg.attributes:
        row = {"Attribute": attr["id"]}
        for name, res in zip(_all_names, _all_results):
            row[name] = res.get(attr["id"], "")
        rows.append(row)
    pd.DataFrame(rows).to_csv(path, index=False)
    return str(path)


def on_export_json():
    global _all_names, _all_results
    if not _all_names:
        return None
    path = SESSION_DIR / "export.json"
    data = {
        "names": _all_names,
        "results": _all_results,
    }
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    return str(path)


def _get_theme():
    themes = {
        "soft": gr.themes.Soft(),
        "monochrome": gr.themes.Monochrome(),
        "glass": gr.themes.Glass(),
        "ocean": gr.themes.Ocean(),
        "default": gr.themes.Default(),
    }
    return themes.get(cfg.theme, gr.themes.Soft())


def create_ui():
    with gr.Blocks(title="Character Analyzer & Blender", theme=_get_theme()) as app:
        gr.Markdown("# Character Analyzer & Blender")

        with gr.Row():
            model_drop = gr.Dropdown(
                label="VLM Model",
                choices=cfg.vlm_model_options,
                value=cfg.vlm_model_id,
                interactive=True,
                scale=3,
            )
            model_btn = gr.Button("Switch Model", variant="secondary", scale=1)
        with gr.Row():
            openai_toggle = gr.Checkbox(label="Use OpenAI Vision API", value=cfg.use_openai, scale=1)
            openai_model_drop = gr.Dropdown(
                label="OpenAI model",
                choices=["gpt-4o-mini", "gpt-4o", "gpt-4-turbo"],
                value=cfg.openai_model,
                interactive=True,
                scale=1,
            )
        model_status = gr.Textbox(label="Model status", value=f"Ready: {cfg.vlm_model_id}", interactive=False)

        with gr.Tab("Upload & Analyze"):
            with gr.Row():
                with gr.Column(scale=1):
                    main_img = gr.Image(type="filepath", label="Main Character", height=280)
                with gr.Column(scale=1):
                    sec1 = gr.Image(type="filepath", label="Sec 1", height=180)
                    sec2 = gr.Image(type="filepath", label="Sec 2", height=180)
                    sec3 = gr.Image(type="filepath", label="Sec 3", height=180)

            with gr.Row():
                analyze_btn = gr.Button("Analyze", variant="primary")
                stop_btn = gr.Button("Stop", variant="stop")
                export_csv_btn = gr.Button("Export CSV")
                export_json_btn = gr.Button("Export JSON")

            status = gr.Textbox(label="Status", value="Ready")
            result_table = gr.Dataframe(label="Attributes", interactive=False, wrap=True)
            export_file = gr.File(label="Download", visible=True)

        with gr.Tab("Blend"):
            sel_table = gr.Dataframe(
                label="Edit Source column (Main / Sec1 / Sec2 / Sec3)",
                interactive=True, wrap=True,
                column_count=(2, "fixed"),
            )
            with gr.Row():
                with gr.Column(scale=1):
                    sd_strength = gr.Slider(0.1, 1.0, value=cfg.sd_strength, step=0.05, label="Inpaint strength")
                    sd_steps = gr.Slider(5, 50, value=cfg.sd_steps, step=1, label="Steps")
                with gr.Column(scale=1):
                    sd_guidance = gr.Slider(1.0, 15.0, value=cfg.sd_guidance, step=0.5, label="CFG guidance")
                    sd_seed = gr.Number(value=-1, label="Seed (-1 = random)", precision=0)
            sd_neg = gr.Textbox(label="Negative prompt", value="ugly, deformed, bad anatomy, extra limbs, blurry, low quality")
            with gr.Row():
                generate_btn = gr.Button("Generate Blend", variant="primary")
            result_img = gr.Image(label="Result", height=400)
            prompt_display = gr.Textbox(label="Prompt", interactive=False)

        with gr.Tab("History"):
            history_gallery = gr.Gallery(label="Past blends", columns=4, rows=2, height=300, object_fit="contain")
            refresh_btn = gr.Button("Refresh History")
            saved_path = gr.Textbox(label="Last saved path", interactive=False)

        with gr.Tab("Sessions"):
            with gr.Row():
                session_drop = gr.Dropdown(label="Load previous session", choices=_list_sessions(), interactive=True, scale=3)
                refresh_sessions_btn = gr.Button("Refresh", scale=1)
            load_btn = gr.Button("Load Session")
            session_status = gr.Textbox(label="Session status")
            session_img = gr.Image(label="Session main image", height=300)

        with gr.Tab("Batch"):
            batch_folder = gr.Textbox(label="Folder path (e.g. C:\\images\\chars)", placeholder="Paste folder path here")
            with gr.Row():
                batch_btn = gr.Button("Analyze Folder", variant="primary")
                batch_stop_btn = gr.Button("Stop", variant="stop")
            batch_status = gr.Textbox(label="Status")
            batch_table = gr.Dataframe(label="Batch results", interactive=False, wrap=True)
            batch_download = gr.File(label="Download CSV")

        # Hidden state for session path
        session_path_hidden = gr.Textbox(visible=False)

        # Wire events
        analyze_btn.click(
            fn=on_analyze,
            inputs=[main_img, sec1, sec2, sec3],
            outputs=[result_table, status, sel_table, history_gallery, session_path_hidden],
        )

        stop_btn.click(
            fn=on_stop,
            outputs=[status],
        )

        export_csv_btn.click(
            fn=on_export_csv,
            outputs=[export_file],
        )

        export_json_btn.click(
            fn=on_export_json,
            outputs=[export_file],
        )

        generate_btn.click(
            fn=on_generate,
            inputs=[sel_table, sd_strength, sd_steps, sd_guidance, sd_seed, sd_neg],
            outputs=[result_img, prompt_display, history_gallery, saved_path],
        )

        refresh_btn.click(
            fn=lambda: _get_history(),
            outputs=[history_gallery],
        )

        load_btn.click(
            fn=on_load_session,
            inputs=[session_drop],
            outputs=[session_img, session_status, result_table, sel_table],
        )

        refresh_sessions_btn.click(
            fn=lambda: gr.update(choices=_list_sessions()),
            outputs=[session_drop],
        )

        model_btn.click(
            fn=on_switch_model,
            inputs=[model_drop],
            outputs=[model_status],
        )

        openai_toggle.change(
            fn=on_toggle_openai,
            inputs=[openai_toggle],
            outputs=[model_status],
        )

        openai_model_drop.change(
            fn=on_set_openai_model,
            inputs=[openai_model_drop],
            outputs=[model_status],
        )

        batch_btn.click(
            fn=on_batch_analyze,
            inputs=[batch_folder],
            outputs=[batch_table, batch_status, batch_download],
        )

        batch_stop_btn.click(
            fn=on_stop,
            outputs=[batch_status],
        )

        app.queue(default_concurrency_limit=1)

    return app


def _list_sessions():
    files = sorted(SESSION_DIR.glob("session_*.json"), reverse=True)
    if not files:
        return ["No sessions yet"]
    return [str(f) for f in files]


def on_switch_model(model_id: str):
    if not model_id:
        return "No model selected"
    cfg.vlm_model_id = model_id
    try:
        analyzer.load()
        return f"Loaded: {model_id}"
    except Exception as e:
        return f"Failed to load {model_id}: {e}"


def on_toggle_openai(use_openai: bool):
    cfg.use_openai = use_openai
    backend = "OpenAI" if use_openai else "local VLM"
    return f"Backend: {backend}"


def on_set_openai_model(model_id: str):
    cfg.openai_model = model_id
    return f"OpenAI model: {model_id}"


def on_stop():
    global _cancel_flag
    _cancel_flag = True
    return "Stopping..."


def _find_images(folder: str) -> list[Path]:
    exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}
    folder_path = Path(folder)
    if not folder_path.is_dir():
        return []
    files = []
    for p in sorted(folder_path.iterdir()):
        if p.suffix.lower() in exts:
            files.append(p)
    return files


def on_batch_analyze(folder_path: str, progress=gr.Progress()):
    if not folder_path:
        return pd.DataFrame(), "Enter a folder path", None

    files = _find_images(folder_path)
    if not files:
        return pd.DataFrame(), f"No images found in {folder_path}", None

    images = []
    names = []
    for p in files:
        try:
            images.append(Image.open(p).convert("RGB"))
            names.append(p.name)
        except Exception:
            continue

    if not images:
        return pd.DataFrame(), "Failed to load any images", None

    progress(0, desc=f"Analyzing {len(images)} images...")
    global _cancel_flag
    _cancel_flag = False
    names, results = analyzer.analyze_all(images, names, progress=progress, should_cancel=lambda: _cancel_flag)

    rows = []
    for attr in cfg.attributes:
        row = {"Attribute": _attr_label(attr["id"])}
        for name, res in zip(names, results):
            row[name] = res.get(attr["id"], "")
        rows.append(row)
    df = pd.DataFrame(rows)

    csv_path = SESSION_DIR / "batch_export.csv"
    df.to_csv(csv_path, index=False)

    return df, f"Analyzed {len(images)} images from {folder_path}", str(csv_path)


if __name__ == "__main__":
    logger.info("Loading models...")
    _load_models()
    app = create_ui()
    app.queue(default_concurrency_limit=1).launch(share=False, server_name="127.0.0.1", server_port=7862)
