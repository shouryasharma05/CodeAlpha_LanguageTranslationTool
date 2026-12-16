import io
import os
import time
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types
from gtts import gTTS

from database import (
    clear_history,
    get_recent_translations,
    get_saved_translation,
    init_db,
    save_translation,
)

load_dotenv()

st.set_page_config(
    page_title="AI Language Translator",
    page_icon="🌐",
    layout="centered",
)


@st.cache_resource
def startup_db() -> bool:
    init_db()
    return True


@st.cache_resource
def get_gemini_client(api_key: str) -> genai.Client:
    """Reuses a single HTTP connection pool across requests."""
    return genai.Client(api_key=api_key)


startup_db()

LANGUAGES = {
    "Auto-Detect": "auto",
    "English": "en",
    "Hindi": "hi",
    "Spanish": "es",
    "French": "fr",
    "German": "de",
    "Japanese": "ja",
    "Korean": "ko",
    "Chinese (Simplified)": "zh-CN",
    "Arabic": "ar",
    "Portuguese": "pt",
    "Russian": "ru",
    "Italian": "it",
    "Bengali": "bn",
    "Tamil": "ta",
    "Telugu": "te",
    "Marathi": "mr",
    "Punjabi": "pa",
}

TARGET_LANGUAGES = {k: v for k, v in LANGUAGES.items() if k != "Auto-Detect"}

# Fastest models first, paired with their lowest supported thinking_level
FAST_MODELS = [
    ("gemini-3.5-flash-lite", "minimal"),
    ("gemini-3.6-flash", "minimal"),
    ("gemini-3.8-flash", "low"),
]

if "translated_text" not in st.session_state:
    st.session_state.translated_text = ""
if "source_lang" not in st.session_state:
    st.session_state.source_lang = "Auto-Detect"
if "target_lang" not in st.session_state:
    st.session_state.target_lang = "Hindi"
if "source_text" not in st.session_state:
    st.session_state.source_text = ""
if "audio_bytes" not in st.session_state:
    st.session_state.audio_bytes = None
if "audio_error" not in st.session_state:
    st.session_state.audio_error = ""
if "translation_source" not in st.session_state:
    st.session_state.translation_source = ""


def _get_secret_key() -> str:
    try:
        return str(st.secrets.get("GEMINI_API_KEY", ""))
    except Exception:
        return ""


def resolve_api_key() -> str:
    api_key = (
        os.getenv("GEMINI_API_KEY")
        or _get_secret_key()
        or st.session_state.get("custom_api_key")
        or ""
    ).strip()
    if not api_key:
        raise ValueError("Missing GEMINI_API_KEY.")
    return api_key


def stream_gemini_translation(
    text: str,
    source_lang: str,
    target_lang: str,
    api_key: str,
    output_placeholder,
) -> tuple[str, str]:
    """Streams translation chunks live into the UI with instant model failover."""
    client = get_gemini_client(api_key)

    source_instruction = (
        "Detect source language"
        if source_lang == "Auto-Detect"
        else f"From {source_lang}"
    )
    prompt = f"{source_instruction} to {target_lang}:\n{text}"

    last_error: Exception | None = None
    for model_name, think_level in FAST_MODELS:
        try:
            config = types.GenerateContentConfig(
                system_instruction=(
                    "Translate accurately, preserving tone and formatting. "
                    "Output ONLY the translation."
                ),
                thinking_config=types.ThinkingConfig(thinking_level=think_level),
            )
            chunks: list[str] = []
            for chunk in client.models.generate_content_stream(
                model=model_name,
                contents=prompt,
                config=config,
            ):
                if chunk.text:
                    chunks.append(chunk.text)
                    output_placeholder.code("".join(chunks), language=None, wrap_lines=True)

            full_text = "".join(chunks).strip()
            if full_text:
                return full_text, model_name
        except Exception as exc:
            last_error = exc
            continue

    raise last_error if last_error else RuntimeError("All models failed to respond.")


@st.cache_data(show_spinner=False, ttl=3600)
def cached_tts_mp3(text: str, lang_code: str) -> bytes | None:
    try:
        tts = gTTS(text=text, lang=lang_code, slow=False)
        audio_buffer = io.BytesIO()
        tts.write_to_fp(audio_buffer)
        audio_buffer.seek(0)
        return audio_buffer.read()
    except Exception:
        return None


def reset_audio_state() -> None:
    st.session_state.audio_bytes = None
    st.session_state.audio_error = ""


def swap_languages() -> None:
    if st.session_state.source_lang != "Auto-Detect":
        old_source = st.session_state.source_lang
        st.session_state.source_lang = st.session_state.target_lang
        st.session_state.target_lang = old_source
        reset_audio_state()
        if st.session_state.translated_text:
            st.session_state.source_text = st.session_state.translated_text
            st.session_state.translated_text = ""
            st.session_state.translation_source = ""


has_env_key = bool((os.getenv("GEMINI_API_KEY") or "").strip())
has_secret_key = bool(_get_secret_key().strip())

# --- Sidebar: Config & SQLite History ---
with st.sidebar:
    st.header("Configuration")
    if has_env_key:
        st.success("Gemini API Key loaded from `.env`")
    elif has_secret_key:
        st.success("Gemini API Key loaded from deployment secrets")
    else:
        st.warning("No `.env` or deployment secret API key detected.")
        st.session_state.custom_api_key = st.text_input(
            "Enter Gemini API Key",
            type="password",
            help="Get a key from Google AI Studio or add GEMINI_API_KEY in app secrets",
        )

    st.markdown("---")
    st.subheader("🕘 Recent History (SQLite)")
    history = get_recent_translations(limit=8)
    if history:
        for item in history:
            preview = item["source_text"][:28] + ("..." if len(item["source_text"]) > 28 else "")
            if st.button(
                f"{item['source_lang']} → {item['target_lang']}: {preview}",
                key=f"hist_{item['id']}",
                use_container_width=True,
            ):
                st.session_state.source_lang = item["source_lang"]
                st.session_state.target_lang = item["target_lang"]
                st.session_state.source_text = item["source_text"]
                st.session_state.translated_text = item["translated_text"]
                st.session_state.translation_source = "Loaded from SQLite history"
                reset_audio_state()
                st.rerun()

        if st.button("🗑️ Clear SQLite History", use_container_width=True):
            clear_history()
            st.rerun()
    else:
        st.caption("No saved translations yet.")

# --- Main UI ---
st.title("🌐 AI Language Translation Tool")
st.write("Low-latency streaming translation backed by SQLite caching, one-click copy, and on-demand audio.")

col1, col2, col3 = st.columns([5, 1, 5])

with col1:
    st.session_state.source_lang = st.selectbox(
        "From",
        options=list(LANGUAGES.keys()),
        index=list(LANGUAGES.keys()).index(st.session_state.source_lang),
        on_change=reset_audio_state,
    )

with col2:
    st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
    st.button(
        "⇄",
        on_click=swap_languages,
        disabled=(st.session_state.source_lang == "Auto-Detect"),
        help="Swap languages (disabled for Auto-Detect)",
        use_container_width=True,
    )

with col3:
    st.session_state.target_lang = st.selectbox(
        "To",
        options=list(TARGET_LANGUAGES.keys()),
        index=list(TARGET_LANGUAGES.keys()).index(st.session_state.target_lang),
        on_change=reset_audio_state,
    )

source_input = st.text_area(
    "Enter text to translate",
    value=st.session_state.source_text,
    height=150,
    placeholder="Type or paste text here...",
)
st.session_state.source_text = source_input

btn_col1, btn_col2 = st.columns([4, 1])
with btn_col1:
    translate_clicked = st.button("Translate ✨", type="primary", use_container_width=True)
with btn_col2:
    if st.button("Clear", use_container_width=True):
        st.session_state.source_text = ""
        st.session_state.translated_text = ""
        st.session_state.translation_source = ""
        reset_audio_state()
        st.rerun()

output_container = st.container()

if translate_clicked:
    cleaned_text = source_input.strip()
    reset_audio_state()
    if not cleaned_text:
        st.warning("Please enter some text before translating.")
    elif st.session_state.source_lang == st.session_state.target_lang:
        st.session_state.translated_text = cleaned_text
        st.session_state.translation_source = "Same source and target language (0 ms)"
    else:
        t0 = time.perf_counter()
        saved = get_saved_translation(
            source_text=cleaned_text,
            source_lang=st.session_state.source_lang,
            target_lang=st.session_state.target_lang,
        )
        if saved:
            elapsed_ms = (time.perf_counter() - t0) * 1000
            st.session_state.translated_text = saved
            st.session_state.translation_source = f"⚡ SQLite cache hit ({elapsed_ms:.1f} ms)"
        else:
            with output_container:
                st.markdown("---")
                st.subheader(f"Translated Text ({st.session_state.target_lang})")
                stream_box = st.empty()
                stream_box.info("Connecting...")

            try:
                api_key = resolve_api_key()
                translated, model_used = stream_gemini_translation(
                    text=cleaned_text,
                    source_lang=st.session_state.source_lang,
                    target_lang=st.session_state.target_lang,
                    api_key=api_key,
                    output_placeholder=stream_box,
                )
                elapsed_s = time.perf_counter() - t0
                st.session_state.translated_text = translated
                st.session_state.translation_source = (
                    f"Streamed via `{model_used}` in {elapsed_s:.2f}s & saved to SQLite"
                )
                save_translation(
                    source_text=cleaned_text,
                    source_lang=st.session_state.source_lang,
                    target_lang=st.session_state.target_lang,
                    translated_text=translated,
                    model_used=model_used,
                )
                st.rerun()
            except ValueError as ve:
                st.error(f"Configuration error: {ve} Add `GEMINI_API_KEY` to `.env`, app secrets, or the sidebar.")
            except Exception as exc:
                st.error(f"Translation failed: {exc}")

if st.session_state.translated_text and not translate_clicked:
    with output_container:
        st.markdown("---")
        st.subheader(f"Translated Text ({st.session_state.target_lang})")
        if st.session_state.translation_source:
            st.caption(st.session_state.translation_source)

        st.code(st.session_state.translated_text, language=None, wrap_lines=True)

        target_code = TARGET_LANGUAGES[st.session_state.target_lang]
        if st.button("🔊 Generate Audio", key="generate_audio_btn"):
            with st.spinner("Generating pronunciation audio..."):
                mp3_data = cached_tts_mp3(st.session_state.translated_text, target_code)
                if mp3_data:
                    st.session_state.audio_bytes = mp3_data
                    st.session_state.audio_error = ""
                else:
                    st.session_state.audio_bytes = None
                    st.session_state.audio_error = "Audio playback is unavailable for this text or language."

        if st.session_state.audio_bytes:
            st.audio(st.session_state.audio_bytes, format="audio/mp3")
        elif st.session_state.audio_error:
            st.caption(st.session_state.audio_error)