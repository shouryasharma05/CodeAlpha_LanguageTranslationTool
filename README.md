# Language Translation Tool

A simple Streamlit web app powered by **Google GenAI**, **gTTS**, and **SQLite** for translating text between languages and listening to spoken audio.

## What It Does

- **Text Translation:** Translates input text using the Google GenAI SDK with a clean Streamlit interface.
- **Text-to-Speech:** Converts translated text into speech using `gTTS`.
- **Translation History:** Saves translations in SQLite via `database.py` and sets up tables automatically with `init_db()`.

## Project Structure

```text
CodeAlpha_LanguageTranslationTool/
├── app.py              # Main Streamlit app and UI
├── database.py         # SQLite setup and history helpers (init_db)
├── requirements.txt    # Project dependencies
└── .gitignore          # Keeps secrets, .venv, and local DB files out of Git
