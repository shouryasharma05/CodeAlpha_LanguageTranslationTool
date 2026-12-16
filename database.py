import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).parent / "translations.db"


def get_connection() -> sqlite3.Connection:
	conn = sqlite3.connect(DB_PATH)
	conn.row_factory = sqlite3.Row
	return conn


def init_db() -> None:
	"""Creates the translations table and lookup index if they do not exist."""
	with get_connection() as conn:
		conn.execute(
			"""
			CREATE TABLE IF NOT EXISTS translations (
				id INTEGER PRIMARY KEY AUTOINCREMENT,
				source_text TEXT NOT NULL,
				source_lang TEXT NOT NULL,
				target_lang TEXT NOT NULL,
				translated_text TEXT NOT NULL,
				model_used TEXT,
				created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
				UNIQUE(source_text, source_lang, target_lang)
			)
			"""
		)
		conn.execute(
			"""
			CREATE INDEX IF NOT EXISTS idx_translations_lookup
			ON translations (source_text, source_lang, target_lang)
			"""
		)
		conn.commit()


def get_saved_translation(
	source_text: str, source_lang: str, target_lang: str
) -> str | None:
	"""Returns a cached translation from SQLite if it exists."""
	with get_connection() as conn:
		row = conn.execute(
			"""
			SELECT translated_text
			FROM translations
			WHERE source_text = ? AND source_lang = ? AND target_lang = ?
			""",
			(source_text, source_lang, target_lang),
		).fetchone()
	return row["translated_text"] if row else None


def save_translation(
	source_text: str,
	source_lang: str,
	target_lang: str,
	translated_text: str,
	model_used: str = "gemini-3.8-flash",
) -> None:
	"""Inserts or updates a translation record in SQLite."""
	with get_connection() as conn:
		conn.execute(
			"""
			INSERT INTO translations (source_text, source_lang, target_lang, translated_text, model_used)
			VALUES (?, ?, ?, ?, ?)
			ON CONFLICT(source_text, source_lang, target_lang)
			DO UPDATE SET translated_text = excluded.translated_text,
						  model_used = excluded.model_used,
						  created_at = CURRENT_TIMESTAMP
			""",
			(source_text, source_lang, target_lang, translated_text, model_used),
		)
		conn.commit()


def get_recent_translations(limit: int = 10) -> list[dict]:
	"""Fetches the most recent translations for display in the UI."""
	with get_connection() as conn:
		rows = conn.execute(
			"""
			SELECT id, source_text, source_lang, target_lang, translated_text, created_at
			FROM translations
			ORDER BY created_at DESC, id DESC
			LIMIT ?
			""",
			(limit,),
		).fetchall()
	return [dict(row) for row in rows]


def clear_history() -> None:
	"""Deletes all saved translations from SQLite."""
	with get_connection() as conn:
		conn.execute("DELETE FROM translations")
		conn.commit()
