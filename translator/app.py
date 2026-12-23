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

import json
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
# Interface text
#
# The page can be shown in Spanish, English or Qom. The Qom text is by the
# project's Qom language expert. Language names, placeholders and pairs are keyed by the corpus column codes
# ("qom", "es") that qomlaq.config.DIRECTIONS uses.
# ---------------------------------------------------------------------------

#: Interface language code -> its name in the switcher, written in that language.
UI_LANGUAGES = {"es": "Español", "en": "English", "qom": "Qom"}
DEFAULT_UI = "es"

PAPER_URL = "https://aclanthology.org/2026.americasnlp-6.17/"
CODE_URL = "https://github.com/alexkblv/qom-mt"

CITATION = (
    "Cotik, V., Korablev, A., Cúneo, P. {and_} Laciana, P. (2026). QomL’aqtaqa: A "
    "Qom–Spanish Parallel Corpus for Natural Language Processing with Machine "
    "Translation Evaluation. {in_} <i>Proceedings of the Sixth Workshop on NLP for "
    "Indigenous Languages of the Americas (AmericasNLP)</i>, 186–202. Association "
    "for Computational Linguistics."
)

UI_TEXT = {
    "es": {
        "html_lang": "es",
        "title": "Traductor qom ⇄ español",
        "langs": {"qom": "Qom", "es": "Español"},
        "placeholders": {
            "qom": "Escribí un texto en qom",
            "es": "Escribí un texto en español",
        },
        "result_placeholder": "La traducción aparece acá",
        "directions_note": (
            "Traduce en las dos direcciones: de qom a español y de español a qom. "
            "Para cambiar de dirección, usá el botón ⇄."
        ),
        "disclaimer": (
            "Esta traducción es automática y experimental. Puede contener errores y "
            "no debe considerarse una traducción de referencia."
        ),
        "translate": "Traducir",
        "copy": "Copiar",
        "copied": "Copiado",
        "chars": ["carácter", "caracteres"],
        # Cloud Run stops the server when nobody uses it, so a visit can start
        # with no model in memory, and each direction has its own model to
        # download and load.
        "wait_note": (
            "El servidor se apaga automáticamente cuando no está en uso, por lo que "
            "la primera traducción puede demorar entre uno y dos minutos. Esto también "
            "puede ocurrir la primera vez que se cambia la dirección de traducción. "
            "Una vez iniciado el servicio, las traducciones siguientes demoran solo "
            "unos segundos."
        ),
        "loading": "Cargando el modelo. La primera vez puede tardar uno o dos minutos.",
        "truncated": (
            "El texto tiene {n} tokens y se recortó a {limit}. "
            "Solo se tradujo la primera parte."
        ),
        "paper": "Artículo",
        "code": "Código del traductor",
        "data": "Datos: se van a publicar en Zenodo",
        "cite_intro": "Si usás el traductor en un trabajo académico, citá el artículo:",
        "citation": CITATION.format(and_="y", in_="En"),
    },
    "en": {
        "html_lang": "en",
        "title": "Qom ⇄ Spanish translator",
        "langs": {"qom": "Qom", "es": "Spanish"},
        "placeholders": {
            "qom": "Type a text in Qom",
            "es": "Type a text in Spanish",
        },
        "result_placeholder": "The translation appears here",
        "directions_note": (
            "It translates both ways: from Qom to Spanish and from Spanish to Qom. "
            "To switch direction, use the ⇄ button."
        ),
        "disclaimer": (
            "This translation is automatic and experimental. It may contain errors "
            "and should not be taken as a reference translation."
        ),
        "translate": "Translate",
        "copy": "Copy",
        "copied": "Copied",
        "chars": ["character", "characters"],
        "wait_note": (
            "The server shuts down on its own when nobody is using it, so the first "
            "translation can take one to two minutes. This can also happen the first "
            "time you switch the translation direction. Once the service is running, "
            "later translations take only a few seconds."
        ),
        "loading": "Loading the model. The first time can take one to two minutes.",
        "truncated": (
            "The text has {n} tokens and was cut to {limit}. "
            "Only the first part was translated."
        ),
        "paper": "Paper",
        "code": "Translator code",
        "data": "Data: to be published on Zenodo",
        "cite_intro": "If you use the translator in academic work, please cite the paper:",
        "citation": CITATION.format(and_="&", in_="In"),
    },
    "qom": {
        "html_lang": "tob",
        "title": "Nsoguiñi qom ⇄ doqshe",
        "langs": {"qom": "Qom l’aqtaqa", "es": "Doqshe l’aqtaqa"},
        "placeholders": {
            "qom": "Idiñi ca ad’aqtac qom",
            "es": "Idiñi ca ad’aqtac doqshe",
        },
        "result_placeholder": "Da nsoguiñi qaila’a na’a",
        "directions_note": (
            "Qansoguiñi qom taỹa doqshe qataq doqshe taỹa qom. "
            "’Aua’uota’a añi negaxashite ⇄ da qanadalaxat da taỹa’gue."
        ),
        "disclaimer": (
            "Ana nsoguiñi mashe lhuottagui qataq qai’igueetac. Ishet da depe’enaxan."
        ),
        "translate": "Qansoguiñi",
        "copy": "Qai’enaxat",
        "copied": "Mashe qai’enaqchiichigui",
        "chars": ["nedec", "nedecpi"],
        "wait_note": (
            "Ñi nsoguiñi ’om da sa qaiuen. Ỹoqo’oye aso hua’añi qansoguiñi ishet da "
            "cad’ac saqaỹaloq da ỹi’oq. Ena taq’en ishet da ’aula’a da ’anadalaxat so "
            "hua’auñi datateega so qansoguiñi. Qomele, da qansoguiñi nache pasa’a da "
            "da maiche d’aqtaxan."
        ),
        "loading": "Qaỹaqtaxaatai’ so nsoguiñi. Da hua’auñi nache cad’ac da qaỹaloqta.",
        "truncated": (
            "Ca nedec da logodaic ({n} n’aqtaqa) chochi qaichiiguet. "
            "Qansoguiñi ndotic aso hua’auñi."
        ),
        "paper": "N’onataxanaqte da qaitaxaỹaxan",
        "code": "Da lataxac da qai’ot so nsoguiñi",
        "data": "Enapi enauac maiche ca nmitaique qataq iuen Zenodo nache hueta’a.",
        "cite_intro": (
            "Da ’aueetac ne’ena nsoguiñi ca n’onatac qaỹoqotchimec paxaguenaxac, "
            "’auchoxot ne’ena n’onatac:"
        ),
        "citation": CITATION.format(and_="y", in_="En"),
    },
}


def _pair(direction_key):
    """The source and target column codes of a direction, e.g. ("qom", "es")."""
    language = LANGUAGES[DIRECTIONS[direction_key]]
    return language.src_col, language.tgt_col


def title_html(t):
    return f'<h1>{t["title"]} <span class="beta">beta</span></h1>'


def subtitle_md(t):
    return f"{t['directions_note']}\n\n{t['disclaimer']}"


def about_html(t):
    """Links open in a new tab, so the translation in progress stays on the page."""
    return f"""
<div class="about">
  <p class="about-links">
    <a href="{PAPER_URL}" target="_blank" rel="noopener">{t["paper"]}</a> ·
    <a href="{CODE_URL}" target="_blank" rel="noopener">{t["code"]}</a> ·
    <span>{t["data"]}</span>
  </p>
  <p>{t["cite_intro"]}</p>
  <p class="about-cite">{t["citation"]}</p>
</div>
"""


# ---------------------------------------------------------------------------
# Translation
# ---------------------------------------------------------------------------


def translate(text, direction_key, ui=DEFAULT_UI):
    """Translate one string. ``ui`` picks the language of the notices."""
    normalized = normalize_text(text or "")
    if not normalized:
        return ""

    t = UI_TEXT[ui]
    language = LANGUAGES[DIRECTIONS[direction_key]]
    if _cache["key"] != direction_key:
        gr.Info(t["loading"])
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
        gr.Warning(t["truncated"].format(n=n_tokens, limit=limit))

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

#: What the browser-side scripts need from UI_TEXT, per interface language.
_JS_TEXT = json.dumps(
    {
        code: {
            "chars": t["chars"],
            "copy": t["copy"],
            "copied": t["copied"],
            "title": f"{t['title']} (beta)",
            "lang": t["html_lang"],
        }
        for code, t in UI_TEXT.items()
    },
    ensure_ascii=False,
)


def _js(body):
    return body.replace("__TEXT__", _JS_TEXT)


#: Runs in the browser, so typing doesn't send the server a request per keystroke.
COUNT_CHARS_JS = _js("""(text, ui) => {
  const [one, many] = __TEXT__[ui].chars;
  const n = [...(text ?? '')].length;
  return `${n} ${n === 1 ? one : many}`;
}""")

#: Runs in the browser. The Textbox copy button doesn't render with
#: container=False, so the result gets its own.
COPY_JS = _js("""(text, ui) => {
  if (!text) return;
  navigator.clipboard.writeText(text);
  const b = document.querySelector("#copy-btn");
  b.textContent = __TEXT__[ui].copied;
  setTimeout(() => { b.textContent = __TEXT__[ui].copy; }, 1500);
}""")

#: Runs in the browser: the tab title and the page's lang attribute, which
#: screen readers and the browser's own translate offer go by.
DOCUMENT_JS = _js("""(ui) => {
  document.title = __TEXT__[ui].title;
  document.documentElement.lang = __TEXT__[ui].lang;
}""")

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
#header {
    align-items: flex-start !important;
    justify-content: space-between !important;
    flex-wrap: wrap !important;
    gap: 8px 16px !important;
}
#header > #title { flex: 1 1 320px; width: auto !important; min-width: 0; }

/* The interface switcher: a small segmented control. The radio inputs stay in
   the page, invisible but focusable, so the keyboard still reaches them. */
#ui-lang {
    flex: 0 0 auto !important;
    width: auto !important;
    min-width: 0 !important;
    padding: 0 !important;
    margin-top: 6px;
    border: none !important;
    background: transparent !important;
    overflow: visible !important;
}
#ui-lang .wrap {
    display: inline-flex; flex-wrap: nowrap; gap: 2px;
    padding: 3px;
    border: 1px solid var(--border-color-primary);
    border-radius: 999px;
    background: var(--background-fill-secondary);
}
#ui-lang label {
    position: relative;
    margin: 0 !important;
    padding: 4px 12px !important;
    border: none !important;
    border-radius: 999px !important;
    background: transparent !important;
    box-shadow: none !important;
    font-size: 0.82rem !important;
    color: var(--body-text-color-subdued) !important;
    cursor: pointer;
}
#ui-lang label span { margin: 0 !important; }
#ui-lang label.selected {
    background: var(--background-fill-primary) !important;
    color: var(--body-text-color) !important;
    font-weight: 600;
    box-shadow: 0 1px 2px rgb(0 0 0 / 0.12) !important;
}
#ui-lang input {
    position: absolute; opacity: 0; width: 1px; height: 1px; margin: 0; pointer-events: none;
}
#ui-lang label:has(input:focus-visible) {
    outline: 2px solid var(--primary-400); outline-offset: 1px;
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
#copy-btn { flex: 0 0 auto !important; min-width: 96px !important; white-space: nowrap; }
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
    #ui-lang { margin: 0 0 12px; }
    #swap-col { min-width: 100% !important; margin: 4px 0 -6px; }
    #swap-btn { transform: rotate(90deg); }
    #src-box, #tgt-box { min-height: 150px; }
    #go-btn { flex-grow: 1 !important; }
}
"""


def _other(direction):
    return "Español -> Qom" if direction == "Qom -> Español" else "Qom -> Español"


def swap(direction, src_text, tgt_text, ui=DEFAULT_UI):
    """Flip the pair and swap the two texts, the way a translator UI is expected
    to behave. With no translation yet, the typed text stays where it is, so a
    swap never deletes what someone wrote."""
    t = UI_TEXT[ui]
    new_dir = _other(direction)
    src_code, tgt_code = _pair(new_dir)
    if tgt_text:
        new_src, new_tgt = tgt_text, src_text or ""
    else:
        new_src, new_tgt = src_text or "", ""
    return (
        new_dir,
        t["langs"][src_code],
        t["langs"][tgt_code],
        gr.update(value=new_src, placeholder=t["placeholders"][src_code]),
        new_tgt,
    )


def set_ui_language(ui, direction):
    """Rewrite every server-rendered text in the chosen interface language."""
    t = UI_TEXT[ui]
    src_code, tgt_code = _pair(direction)
    return (
        title_html(t),
        subtitle_md(t),
        t["langs"][src_code],
        t["langs"][tgt_code],
        gr.update(placeholder=t["placeholders"][src_code]),
        gr.update(placeholder=t["result_placeholder"]),
        gr.update(value=t["translate"]),
        gr.update(value=t["copy"]),
        t["wait_note"],
        about_html(t),
    )


_t0 = UI_TEXT[DEFAULT_UI]
_src0, _tgt0 = _pair(DEFAULT_DIRECTION)

with gr.Blocks(title=f"{_t0['title']} (beta)", analytics_enabled=False) as demo:
    # The direction lives in a hidden textbox. A gr.State would make Gradio keep
    # a heartbeat connection open for every open tab, and on Cloud Run an open
    # connection keeps the instance running and billed. The interface language
    # lives in its own switcher for the same reason.
    direction = gr.Textbox(DEFAULT_DIRECTION, visible=False)

    with gr.Column(elem_id="app-wrap"):
        with gr.Row(elem_id="header"):
            title = gr.HTML(title_html(_t0), elem_id="title")
            ui_lang = gr.Radio(
                [(name, code) for code, name in UI_LANGUAGES.items()],
                value=DEFAULT_UI,
                label="Idioma · Language",
                show_label=False,
                container=False,
                scale=0,
                min_width=0,
                elem_id="ui-lang",
            )
        subtitle = gr.Markdown(subtitle_md(_t0), elem_id="subtitle")

        with gr.Row(elem_id="panels"):
            with gr.Column(scale=10, min_width=200):
                src_label = gr.Markdown(_t0["langs"][_src0], elem_id="src-lang")
                src = gr.Textbox(
                    lines=8,
                    max_lines=8,
                    show_label=False,
                    container=False,
                    placeholder=_t0["placeholders"][_src0],
                    elem_id="src-box",
                )
                with gr.Row(elem_id="src-actions"):
                    counter = gr.Markdown(f"0 {_t0['chars'][1]}", elem_id="counter")
                    btn = gr.Button(
                        _t0["translate"], variant="primary", elem_id="go-btn",
                        scale=0, min_width=140,
                    )
            with gr.Column(scale=1, min_width=64, elem_id="swap-col"):
                swap_btn = gr.Button("⇄", elem_id="swap-btn", variant="secondary")
            with gr.Column(scale=10, min_width=200):
                tgt_label = gr.Markdown(_t0["langs"][_tgt0], elem_id="tgt-lang")
                tgt = gr.Textbox(
                    lines=8,
                    max_lines=8,
                    show_label=False,
                    container=False,
                    interactive=False,
                    placeholder=_t0["result_placeholder"],
                    elem_id="tgt-box",
                )
                with gr.Row(elem_id="tgt-actions"):
                    copy_btn = gr.Button(
                        _t0["copy"], variant="secondary",
                        elem_id="copy-btn", scale=0, min_width=96,
                    )

        wait_note = gr.Markdown(_t0["wait_note"], elem_id="wait-note")
        about = gr.HTML(about_html(_t0), elem_id="about")

    src.change(None, inputs=[src, ui_lang], outputs=counter, js=COUNT_CHARS_JS)
    copy_btn.click(None, inputs=[tgt, ui_lang], js=COPY_JS)
    swap_btn.click(
        swap,
        inputs=[direction, src, tgt, ui_lang],
        outputs=[direction, src_label, tgt_label, src, tgt],
    )
    btn.click(
        translate,
        inputs=[src, direction, ui_lang],
        outputs=[tgt],
        concurrency_limit=1,
    )

    # Gradio's page template says lang="en"; this runs in the browser only, so
    # it costs no request. Switching language never waits behind a
    # translation, and it changes only text, so it shows no progress overlay.
    demo.load(None, inputs=ui_lang, js=DOCUMENT_JS)
    ui_lang.change(None, inputs=ui_lang, js=DOCUMENT_JS)
    ui_lang.change(None, inputs=[src, ui_lang], outputs=counter, js=COUNT_CHARS_JS)
    ui_lang.change(
        set_ui_language,
        inputs=[ui_lang, direction],
        outputs=[
            title, subtitle, src_label, tgt_label, src, tgt,
            btn, copy_btn, wait_note, about,
        ],
        concurrency_limit=None,
        show_progress="hidden",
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
