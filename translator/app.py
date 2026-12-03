"""
Qom <-> Spanish translator (beta).

Serves the qom-nlp/qom-mt-v2 NLLB-200-distilled-600M fine-tunes from a PRIVATE
org, read with a read-only HF token in the HF_TOKEN environment variable. The
models never become public; only this translator UI is public.

Text normalization, language tags and decoding come from the qomlaq package in
this repository, so the demo normalizes and decodes exactly the way evaluation
does. Nothing here augments the model: there is no glossary, no fallback model
and no post-editing, so what the UI shows is what the model does.

--- Why this file overrides the checkpoint config -------------------------------

The published checkpoints declare ``tie_word_embeddings: true`` but store
``lm_head.weight`` and ``model.shared.weight`` as different tensors -- they
differ in all 256206 rows (mean |diff| 0.16). The trained output projection is
``lm_head``. A loader that honored the config would overwrite it with
``model.shared`` and silently emit fluent-looking garbage.

The model repo is read-only to us, so the override lives here instead:
``tie_word_embeddings=False`` is passed at load time, and ``_assert_untied``
re-checks the loaded weights. Both are deliberate; do not remove either without
re-running smoke_test.py.
"""

import os

import gradio as gr
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from qomlaq.config import DIRECTIONS as LANGUAGES
from qomlaq.config import GENERATION
from qomlaq.generate import LoadedModel
from qomlaq.generate import translate as translate_batch
from qomlaq.normalize import normalize_text

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

VARIANT = os.environ.get("QOM_VARIANT", "strat")  # "strat" or "nostrat"
REPO = "qom-nlp/qom-mt-v2"
HF_TOKEN = os.environ.get("HF_TOKEN")  # required, no silent fallback
PRELOAD = os.environ.get("QOM_PRELOAD", "1") == "1"

#: UI label -> pipeline direction. Tags and columns come from qomlaq.config.
DIRECTIONS = {
    "Español -> Qom": "es2qom",
    "Qom -> Español": "qom2es",
}

DEFAULT_DIRECTION = "Qom -> Español"


def subfolder(direction: str) -> str:
    return f"qom-mt-v2-{VARIANT}/qom-mt-v2-{VARIANT}-{direction}"


# ---------------------------------------------------------------------------
# Loading
#
# One-slot cache: hold only the most recently used model. Loaded in float32,
# each direction takes ~5.6 GB, so two at once would double the memory the
# host needs.
# ---------------------------------------------------------------------------

_cache = {"key": None, "tok": None, "model": None}


def _require_token() -> str:
    if not HF_TOKEN:
        raise RuntimeError(
            "HF_TOKEN is not set. The models are private, and without an explicit "
            "token huggingface_hub falls back to any cached login on the machine, "
            "which would make this work locally and fail when deployed. Export it "
            "from .env (run.sh does this)."
        )
    return HF_TOKEN


def _assert_untied(model) -> None:
    """The trained output projection must survive loading. See module docstring."""
    lm_head = model.lm_head.weight
    shared = model.model.shared.weight
    if lm_head.data_ptr() == shared.data_ptr() or torch.equal(lm_head, shared):
        raise RuntimeError(
            "lm_head.weight was tied to model.shared.weight during loading. The "
            "trained output projection has been overwritten and this model would "
            "emit fluent-looking garbage. This means the installed transformers "
            f"({__import__('transformers').__version__}) honors the checkpoint's "
            "tie_word_embeddings flag despite the tie_word_embeddings=False "
            "override. Do not serve translations. Pin transformers to the version "
            "in requirements.txt."
        )


def _load(direction_key):
    if _cache["key"] == direction_key:
        return _cache["tok"], _cache["model"]

    token = _require_token()
    direction = DIRECTIONS[direction_key]

    # Drop the previous model before allocating the next one, so peak RSS stays
    # at one checkpoint rather than two.
    _cache.update({"key": None, "tok": None, "model": None})

    tok = AutoTokenizer.from_pretrained(
        REPO,
        subfolder=subfolder(direction),
        src_lang=LANGUAGES[direction].src_lang,
        token=token,
    )
    model = AutoModelForSeq2SeqLM.from_pretrained(
        REPO,
        subfolder=subfolder(direction),
        token=token,
        tie_word_embeddings=False,  # see module docstring; not optional
        # The checkpoints are float16, but PyTorch's float16 matmul on x86 CPUs
        # without AVX512-FP16 takes a fallback path 40-500x slower than float32
        # (pytorch/pytorch#146508), and Cloud Run doesn't say which CPU it uses.
        dtype=torch.float32,
    )
    _assert_untied(model)
    model.eval()

    _cache.update({"key": direction_key, "tok": tok, "model": model})
    return tok, model


# ---------------------------------------------------------------------------
# Translation
# ---------------------------------------------------------------------------


def translate(text, direction_key):
    """Translate one string."""
    normalized = normalize_text(text or "")
    if not normalized:
        return ""

    language = LANGUAGES[DIRECTIONS[direction_key]]
    if _cache["key"] != direction_key:
        gr.Info(LOADING_MESSAGE)
    tok, model = _load(direction_key)
    loaded = LoadedModel(model=model, tokenizer=tok, device=str(model.device))

    tok.src_lang = language.src_lang
    n_tokens = len(tok(normalized)["input_ids"])
    translation = translate_batch(
        [normalized], loaded,
        src_lang=language.src_lang, tgt_lang=language.tgt_lang, progress=False,
    )[0]

    limit = GENERATION.max_source_length
    if n_tokens > limit:
        gr.Warning(
            f"El texto tiene {n_tokens} tokens y se recortó a {limit}. "
            "Solo se tradujo la primera parte."
        )

    return translation


# ---------------------------------------------------------------------------
# UI
#
# Two panels, each headed by its own language name, with the swap control
# between them. The pair is what you manipulate, so it sits where you read it,
# and each name stays with its text when the panels stack on a phone. The
# Traducir button sits under the text it acts on, so on a phone it comes before
# the result rather than after it.
#
# Everything is targeted by elem_id. Gradio 6 renders elem_classes on Column
# without emitting the class, and its own layout CSS overrides height on
# stretched flex children, so ids are the only stable hook here.
# ---------------------------------------------------------------------------

LANG_LABELS = {
    "Qom -> Español": ("Qom", "Español"),
    "Español -> Qom": ("Español", "Qom"),
}

PLACEHOLDERS = {
    "Qom": "Escribí un texto en qom",
    "Español": "Escribí un texto en español",
}

RESULT_PLACEHOLDER = "La traducción aparece acá"

DIRECTIONS_NOTE = (
    "Traduce en las dos direcciones: de qom a español y de español a qom. "
    "Para cambiar de dirección, usá el botón ⇄."
)

DISCLAIMER = (
    "Esta traducción es automática y experimental. Puede contener errores y no "
    "debe considerarse una traducción de referencia."
)

#: Cloud Run stops the server when nobody uses it, so a visit can start with no
#: model in memory, and each direction has its own model to download and load.
WAIT_NOTE = (
    "El servidor se apaga automáticamente cuando no está en uso, por lo que la "
    "primera traducción puede demorar entre uno y dos minutos. Esto también puede "
    "ocurrir la primera vez que se cambia la dirección de traducción. Una vez "
    "iniciado el servicio, las traducciones siguientes demoran solo unos segundos."
)

PAPER_URL = "https://aclanthology.org/2026.americasnlp-6.17/"
CODE_URL = "https://github.com/alexkblv/qom-mt"

#: Links open in a new tab, so the translation in progress stays on the page.
ABOUT_HTML = f"""
<div class="about">
  <p class="about-links">
    <a href="{PAPER_URL}" target="_blank" rel="noopener">Artículo</a> ·
    <a href="{CODE_URL}" target="_blank" rel="noopener">Código del traductor</a> ·
    <span>Datos: se van a publicar en Zenodo</span>
  </p>
  <p>Si usás el traductor en un trabajo académico, citá el artículo:</p>
  <p class="about-cite">Cotik, V., Korablev, A., Cúneo, P. y Laciana, P. (2026).
  QomL’aqtaqa: A Qom–Spanish Parallel Corpus for Natural Language Processing with
  Machine Translation Evaluation. En <i>Proceedings of the Sixth Workshop on NLP for
  Indigenous Languages of the Americas (AmericasNLP)</i>, 186–202. Association for
  Computational Linguistics.</p>
</div>
"""

LOADING_MESSAGE = "Cargando el modelo. La primera vez puede tardar uno o dos minutos."

#: Runs in the browser, so typing doesn't send the server a request per keystroke.
COUNT_CHARS_JS = "(text) => `${[...(text ?? '')].length} caracteres`"

#: Runs in the browser. The Textbox copy button doesn't render with
#: container=False, so the result gets its own.
COPY_JS = """(text) => {
  if (!text) return;
  navigator.clipboard.writeText(text);
  const b = document.querySelector("#copy-btn");
  b.textContent = "Copiado";
  setTimeout(() => { b.textContent = "Copiar"; }, 1500);
}"""

#: Ctrl+Enter (Cmd+Enter on a Mac) in the source panel translates.
SHORTCUT_JS = """
<script>
document.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && (e.ctrlKey || e.metaKey) && e.target.closest("#src-box")) {
    e.preventDefault();
    document.querySelector("#go-btn")?.click();
  }
});
</script>
"""

THEME = gr.themes.Soft(
    primary_hue="emerald",
    neutral_hue="slate",
    radius_size="lg",
    font=["system-ui", "-apple-system", "Segoe UI", "Roboto", "sans-serif"],
)

CSS = """
#app-wrap { max-width: 1040px; margin: 0 auto; gap: 0 !important; }

#title h1 {
    font-size: 1.6rem !important;
    font-weight: 700 !important;
    letter-spacing: -0.01em;
    margin: 4px 0 6px !important;
}
#title, #title > div { padding: 0 !important; }
#title h1 span.beta {
    display: inline-block; vertical-align: 0.25em; margin-left: 8px;
    font-size: 0.72rem; font-weight: 600; letter-spacing: 0.04em;
    text-transform: uppercase;
    color: var(--primary-700);
    background: var(--primary-50);
    border: 1px solid var(--primary-200);
    border-radius: 999px;
    padding: 2px 9px;
}
#subtitle p {
    color: var(--body-text-color-subdued) !important;
    font-size: 0.92rem !important;
    line-height: 1.5 !important;
    max-width: 68ch;
    margin: 0 0 6px !important;
}
#subtitle p:last-child { margin-bottom: 22px !important; }

#src-lang p, #tgt-lang p {
    font-weight: 600 !important;
    font-size: 1.05rem !important;
    min-height: 44px;
    display: flex; align-items: center;
    margin: 0 0 2px 4px !important;
}
#swap-col { align-items: center !important; }
#swap-btn {
    border-radius: 999px !important;
    min-width: 44px !important;
    max-width: 44px !important;
    height: 44px !important;
    font-size: 1.15rem !important;
    padding: 0 !important;
    line-height: 1 !important;
    flex-grow: 0 !important;
}

#src-box, #tgt-box {
    border: 1px solid var(--border-color-primary) !important;
    border-radius: 16px !important;
    background: var(--background-fill-primary) !important;
    padding: 14px 18px !important;
    min-height: 220px;
    transition: border-color 150ms ease-out, box-shadow 150ms ease-out;
}
#src-box:focus-within {
    border-color: var(--primary-400) !important;
    box-shadow: 0 0 0 3px var(--primary-100) !important;
}
#tgt-box { background: var(--background-fill-secondary) !important; }
#src-box textarea, #tgt-box textarea {
    font-size: 1.2rem !important;
    line-height: 1.55 !important;
    border: none !important;
    box-shadow: none !important;
    outline: none !important;
    background: transparent !important;
    padding: 0 !important;
    resize: none !important;
}

#src-actions { align-items: center !important; margin-top: 10px; flex-wrap: nowrap !important; }
#counter p {
    font-size: 0.8rem !important;
    color: var(--body-text-color-subdued) !important;
    margin: 0 0 0 6px !important;
}
#tgt-actions { justify-content: flex-end !important; margin-top: 10px; }
#copy-btn { flex-grow: 0 !important; min-width: 96px !important; }
#go-btn { min-width: 140px !important; flex-grow: 0 !important; margin-left: auto; }

#wait-note p {
    font-size: 0.82rem !important;
    color: var(--body-text-color-subdued) !important;
    max-width: 68ch;
    margin: 26px 0 0 !important;
}
#about, #about > div { padding: 0 !important; }
#about .about {
    margin-top: 18px; padding-top: 14px;
    border-top: 1px solid var(--border-color-primary);
    font-size: 0.82rem; line-height: 1.5;
    color: var(--body-text-color-subdued);
    max-width: 68ch;
}
#about .about p, #about .about span {
    margin: 0 0 6px !important;
    font-size: 0.82rem !important;
    color: var(--body-text-color-subdued) !important;
}
#about .about-links a {
    color: var(--link-text-color) !important; font-weight: 600;
}
#about .about p.about-cite { font-size: 0.78rem !important; }
#about .about i { color: inherit !important; }
footer { display: none !important; }

/* On a phone the three columns stack: source, then the swap control on its
   own line turned to point up and down, then the result. */
@media (max-width: 720px) {
    #title h1 { font-size: 1.35rem !important; }
    #swap-col { min-width: 100% !important; margin: 4px 0 -6px; }
    #swap-btn { transform: rotate(90deg); }
    #src-box, #tgt-box { min-height: 150px; }
    #go-btn { flex-grow: 1 !important; }
}
"""


def _other(direction):
    return "Español -> Qom" if direction == "Qom -> Español" else "Qom -> Español"


def swap(direction, src_text, tgt_text):
    """Flip the pair and swap the two texts, the way a translator UI is expected
    to behave. With no translation yet, the typed text stays where it is, so a
    swap never deletes what someone wrote."""
    new_dir = _other(direction)
    src_lbl, tgt_lbl = LANG_LABELS[new_dir]
    if tgt_text:
        new_src, new_tgt = tgt_text, src_text or ""
    else:
        new_src, new_tgt = src_text or "", ""
    return (
        new_dir,
        src_lbl,
        tgt_lbl,
        gr.update(value=new_src, placeholder=PLACEHOLDERS[src_lbl]),
        new_tgt,
    )


_src0, _tgt0 = LANG_LABELS[DEFAULT_DIRECTION]

with gr.Blocks(
    title="Traductor qom ⇄ español (beta)", analytics_enabled=False
) as demo:
    # The direction lives in a hidden textbox. A gr.State would make Gradio keep
    # a heartbeat connection open for every open tab, and on Cloud Run an open
    # connection keeps the instance running and billed.
    direction = gr.Textbox(DEFAULT_DIRECTION, visible=False)

    with gr.Column(elem_id="app-wrap"):
        gr.HTML(
            '<h1>Traductor qom ⇄ español <span class="beta">beta</span></h1>',
            elem_id="title",
        )
        gr.Markdown(f"{DIRECTIONS_NOTE}\n\n{DISCLAIMER}", elem_id="subtitle")

        with gr.Row(elem_id="panels"):
            with gr.Column(scale=10, min_width=200):
                src_label = gr.Markdown(_src0, elem_id="src-lang")
                src = gr.Textbox(
                    lines=8,
                    max_lines=8,
                    show_label=False,
                    container=False,
                    placeholder=PLACEHOLDERS[_src0],
                    elem_id="src-box",
                )
                with gr.Row(elem_id="src-actions"):
                    counter = gr.Markdown("0 caracteres", elem_id="counter")
                    btn = gr.Button(
                        "Traducir", variant="primary", elem_id="go-btn",
                        scale=0, min_width=140,
                    )
            with gr.Column(scale=1, min_width=64, elem_id="swap-col"):
                swap_btn = gr.Button("⇄", elem_id="swap-btn", variant="secondary")
            with gr.Column(scale=10, min_width=200):
                tgt_label = gr.Markdown(_tgt0, elem_id="tgt-lang")
                tgt = gr.Textbox(
                    lines=8,
                    max_lines=8,
                    show_label=False,
                    container=False,
                    interactive=False,
                    placeholder=RESULT_PLACEHOLDER,
                    elem_id="tgt-box",
                )
                with gr.Row(elem_id="tgt-actions"):
                    copy_btn = gr.Button(
                        "Copiar", variant="secondary",
                        elem_id="copy-btn", scale=0, min_width=96,
                    )

        gr.Markdown(WAIT_NOTE, elem_id="wait-note")
        gr.HTML(ABOUT_HTML, elem_id="about")

    src.change(None, inputs=src, outputs=counter, js=COUNT_CHARS_JS)
    copy_btn.click(None, inputs=tgt, js=COPY_JS)
    swap_btn.click(
        swap,
        inputs=[direction, src, tgt],
        outputs=[direction, src_label, tgt_label, src, tgt],
    )
    btn.click(
        translate,
        inputs=[src, direction],
        outputs=[tgt],
        concurrency_limit=1,
    )

demo.queue(max_size=20, default_concurrency_limit=1)

if __name__ == "__main__":
    if PRELOAD:
        # Load at boot, so a bad token or pin fails before the UI opens. The
        # container sets QOM_PRELOAD=0: Cloud Run holds a visitor's first
        # request until the app listens, so there the model loads on the first
        # translation instead, where the UI can say that it's loading.
        print(f"Preloading {DEFAULT_DIRECTION} ...", flush=True)
        _load(DEFAULT_DIRECTION)
        print("Ready.", flush=True)
    # Gradio 6 takes theme, css and head at launch(), not on Blocks().
    demo.launch(theme=THEME, css=CSS, head=SHORTCUT_JS)
