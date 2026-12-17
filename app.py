"""Cram Clash web app (Gradio). Run:  python app.py   then open http://127.0.0.1:60004

This file only lays out the page and connects buttons to functions in src/ui.py.
All game logic lives in src/ (and is tested there).
"""

from __future__ import annotations

from pathlib import Path

import gradio as gr

from src import ui

ROOT = Path(__file__).resolve().parent
MODES = [(label, key) for key, label in ui.MODE_LABELS.items()]     # (shown text, value)


def refresh(session: ui.Session):
    """Redraw everything from the session. Every button returns this same list of outputs."""
    playing = ui.is_playing(session)
    mcq = playing and session.game.mode == "mcq"
    seasonal_next = bool(session.seasonal_queue) and session.game is not None and session.game.is_over
    return (
        session,
        ui.render_message(session),
        ui.render_board(session),
        ui.render_progress(session),
        gr.update(choices=ui.topic_names(session)),
        gr.update(choices=ui.saved_lectures()),
        gr.update(visible=playing and not mcq),                   # open-ended controls
        gr.update(value=""),                                       # clear the guess box
        gr.update(visible=mcq),                                    # multiple-choice controls
        gr.update(choices=ui.mcq_options(session), value=None),
        gr.update(visible=playing),                                # clue controls
        gr.update(choices=ui.clue_tiles(session), value=None),
        gr.update(visible=seasonal_next),                          # "Next Seasonal round"
    )


def handler(action):
    """Wrap a src/ui.py function so it runs safely (see ui.run_safely) and the page is redrawn after it."""
    def run(session, *args):
        """Run the action with this tab's session, then redraw everything."""
        return refresh(ui.run_safely(action, session, *args))
    return run


with gr.Blocks(title="Cram Clash") as demo:
    session = gr.State(None)

    gr.HTML('<div class="cc-header"><div class="cc-logo">CRAM<span>CLASH</span></div>'
            '<div class="cc-tagline">Your lecture, turned into a game show.</div></div>')

    with gr.Row(equal_height=False):
        with gr.Column(scale=2, min_width=300, elem_classes="cc-side"):
            gr.Markdown("### 1 · Lecture")
            upload = gr.File(label="Upload a lecture (PDF, .txt or .md)", file_types=[".pdf", ".txt", ".md"],
                             type="filepath")
            with gr.Row():
                saved = gr.Dropdown(label="…or open a saved one", choices=ui.saved_lectures(), scale=3)
                open_btn = gr.Button("Open", scale=1)

            gr.Markdown("### 2 · Topics")
            progress = gr.HTML(ui.render_progress(ui.Session()))
            topic = gr.Dropdown(label="Topic", choices=[])
            mode = gr.Radio(MODES, value="open", label="Mode")
            with gr.Row():
                play_btn = gr.Button("Play topic", variant="primary")
                seasonal_btn = gr.Button("Seasonal Quiz")

        with gr.Column(scale=3, min_width=420):
            message = gr.HTML(ui.render_message(ui.Session()))
            board = gr.HTML(ui.render_board(ui.Session()))

            with gr.Row(visible=False) as open_controls:
                guess = gr.Textbox(placeholder="Type a guess and press Enter", show_label=False, scale=4,
                                   max_length=80)
                guess_btn = gr.Button("Guess", variant="primary", scale=1)
            with gr.Column(visible=False) as mcq_controls:
                option = gr.Radio([], label="Pick an answer")
                pick_btn = gr.Button("Lock it in", variant="primary")
            with gr.Row(visible=False) as clue_controls:
                clue_tile = gr.Dropdown(label="Clue for tile (halves its points)", choices=[], scale=3)
                clue_btn = gr.Button("Show clue", scale=1)
            next_btn = gr.Button("Next Seasonal round ▶", variant="primary", visible=False)

    outputs = [session, message, board, progress, topic, saved, open_controls, guess,
               mcq_controls, option, clue_controls, clue_tile, next_btn]

    upload.upload(handler(ui.upload_lecture), [session, upload], outputs)
    open_btn.click(handler(ui.open_saved_lecture), [session, saved], outputs)
    play_btn.click(handler(ui.start_round), [session, topic, mode], outputs)
    seasonal_btn.click(handler(ui.start_seasonal), [session, mode], outputs)
    next_btn.click(handler(ui.next_seasonal), [session], outputs)
    guess.submit(handler(ui.submit_guess), [session, guess], outputs)
    guess_btn.click(handler(ui.submit_guess), [session, guess], outputs)
    pick_btn.click(handler(ui.submit_pick), [session, option], outputs)
    clue_btn.click(handler(ui.ask_clue), [session, clue_tile], outputs)


if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=60004, max_file_size="20mb",
                css_paths=[ROOT / "static" / "style.css"], theme=gr.themes.Soft())
