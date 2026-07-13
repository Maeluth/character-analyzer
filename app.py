from __future__ import annotations

import json
import pandas as pd
from pathlib import Path
from datetime import datetime

import gradio as gr
from PIL import Image

from config import Config
from analyzer import CharacterAnalyzer
from blender import CharacterBlender


cfg = Config()
analyzer = CharacterAnalyzer(cfg)
blender = CharacterBlender(cfg)

_all_names: list[str] = []
_all_results: list[dict[str, str]] = []
_main_pil: Image.Image | None = None

SESSION_DIR = Path("sessions")
SESSION_DIR.mkdir(exist_ok=True)


def _load_models():
    analyzer.load()
    blender.load()


def _attr_label(aid: str) -> str:
    for a in cfg.attributes:
        if a["id"] == aid:
            return a["question"].split("?")[0][:35]
    return aid


def _save_session(names, results, main_path):
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    data = {
        "timestamp": ts,
        "main_path": main_path,
        "names": names,
        "results": results,
    }
    path = SESSION_DIR / f"session_{ts}.json"
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    return str(path)


def _load_session(path):
    with open(path) as f:
        return json.load(f)


def on_analyze(main_path, sec1, sec2, sec3):
    global _all_names, _all_results, _main_pil
    if main_path is None:
        return pd.DataFrame(), "Upload main image!", pd.DataFrame(), [], ""

    _main_pil = Image.open(main_path).convert("RGB")
    images = [_main_pil]
    names = ["Main"]
    for s in [sec1, sec2, sec3]:
        if s is not None:
            images.append(Image.open(s).convert("RGB"))
            names.append(f"Sec{len(names)}")

    _all_names, _all_results = analyzer.analyze_all(images, names)

    # Build analysis table
    rows = []
    for attr in cfg.attributes:
        row = {"Attribute": _attr_label(attr["id"])}
        for name, res in zip(names, _all_results):
            row[name] = res.get(attr["id"], "")
        rows.append(row)
    df = pd.DataFrame(rows)

    # Build selection table
    sel_rows = []
    for attr in cfg.attributes:
        sel_rows.append({
            "Attribute": _attr_label(attr["id"]),
            "Source": "Main",
        })
    sel_df = pd.DataFrame(sel_rows)

    # Save session
    session_path = _save_session(names, _all_results, main_path)

    return df, f"Analyzed {len(names)} characters!", sel_df, _get_history(), session_path


def on_generate(sel_df: pd.DataFrame):
    global _all_names, _all_results, _main_pil
    if not _all_names or _main_pil is None:
        return None, "Analyze first!", [], ""

    selections = {}
    for _, row in sel_df.iterrows():
        attr_label = row["Attribute"]
        source = str(row["Source"]).strip()
        for attr in cfg.attributes:
            if _attr_label(attr["id"]) == attr_label:
                for i, name in enumerate(_all_names):
                    if source.lower() == name.lower():
                        selections[attr["id"]] = str(i)
                        break
                break

    prompt, neg = blender.build_prompt(_all_names, _all_results, selections)
    print(f"Prompt: {prompt}", flush=True)

    result = blender.generate(_main_pil, prompt, neg)
    save_path = blender.save_result(result, prompt)

    return result, f"Done! Prompt: {prompt[:150]}...", _get_history(), save_path


def on_load_session(session_path: str):
    global _all_names, _all_results, _main_pil
    if not session_path:
        return None, "Select a session", pd.DataFrame(), pd.DataFrame()

    data = _load_session(session_path)
    _all_names = data["names"]
    _all_results = data["results"]
    _main_pil = Image.open(data["main_path"]).convert("RGB")

    # Rebuild tables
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

    return _main_pil, f"Loaded session: {Path(session_path).stem}", df, sel_df


def _get_history():
    items = []
    for p in sorted(blender.history_dir.glob("*.png"), reverse=True)[:20]:
        txt = p.with_suffix(".txt")
        label = p.stem
        if txt.exists():
            label = txt.read_text().strip()[:50] + "..."
        items.append((str(p), label))
    return items


def create_ui():
    with gr.Blocks(title="Character Analyzer & Blender") as app:
        gr.Markdown("# Character Analyzer & Blender")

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

            status = gr.Textbox(label="Status", value="Ready")
            result_table = gr.Dataframe(label="Attributes", interactive=False, wrap=True)

        with gr.Tab("Blend"):
            sel_table = gr.Dataframe(
                label="Edit Source column (Main / Sec1 / Sec2 / Sec3)",
                interactive=True, wrap=True,
                column_count=(2, "fixed"),
            )
            generate_btn = gr.Button("Generate Blend", variant="primary")
            result_img = gr.Image(label="Result", height=400)
            prompt_display = gr.Textbox(label="Prompt", interactive=False)

        with gr.Tab("History"):
            history_gallery = gr.Gallery(label="Past blends", columns=4, rows=2, height=300, object_fit="contain")
            refresh_btn = gr.Button("Refresh History")
            saved_path = gr.Textbox(label="Last saved path", interactive=False)

        with gr.Tab("Sessions"):
            session_drop = gr.Dropdown(label="Load previous session", choices=_list_sessions(), interactive=True)
            load_btn = gr.Button("Load Session")
            session_status = gr.Textbox(label="Session status")
            session_img = gr.Image(label="Session main image", height=300)

        # Hidden state for session path
        session_path_hidden = gr.Textbox(visible=False)

        # Wire events
        analyze_btn.click(
            fn=on_analyze,
            inputs=[main_img, sec1, sec2, sec3],
            outputs=[result_table, status, sel_table, history_gallery, session_path_hidden],
        )

        generate_btn.click(
            fn=on_generate,
            inputs=[sel_table],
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

        # Refresh sessions list on tab select
        def _refresh_sessions():
            return gr.update(choices=_list_sessions())

        app.queue(default_concurrency_limit=1)

    return app


def _list_sessions():
    files = sorted(SESSION_DIR.glob("session_*.json"), reverse=True)
    if not files:
        return ["No sessions yet"]
    return [str(f) for f in files]


if __name__ == "__main__":
    print("Loading models...", flush=True)
    _load_models()
    app = create_ui()
    app.queue(default_concurrency_limit=1).launch(share=False, server_name="127.0.0.1", server_port=7862)
