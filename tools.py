import json
import re
from pathlib import Path

# Пути к файлам проекта
BASE_DIR = Path(__file__).parent
GLOSSARY_PATH = BASE_DIR / "glossary.json"
NOTES_DIR = BASE_DIR / "notes"


def add_numbers(a, b):
    """Складывает два числа."""
    return a + b


def _term_matches(search_term: str, candidate: str) -> bool:
    """Гибкое сравнение: точное совпадение или вхождение по основе слова."""
    search_term = search_term.strip().lower()
    candidate = str(candidate).strip().lower()

    if not search_term or not candidate:
        return False

    if candidate == search_term:
        return True

    if candidate.endswith(("ие", "ия")):
        stem = candidate[:-2]
    elif candidate.endswith(("ь", "я")):
        stem = candidate[:-1]
    else:
        stem = candidate

    if len(stem) >= 5 and stem in search_term:
        return True

    return bool(
        re.search(r"(?<!\w)" + re.escape(candidate) + r"(?!\w)", search_term)
    )


def lookup_glossary(term):
    """Ищет определение психологического термина в словаре."""

    if not GLOSSARY_PATH.exists():
        return "Файл glossary.json не найден."

    try:
        with open(GLOSSARY_PATH, "r", encoding="utf-8") as file:
            glossary = json.load(file)

        search_term = str(term).strip().lower()

        if not search_term:
            return "Термин не найден в глоссарии."

        if isinstance(glossary, dict):
            for key, value in glossary.items():
                if _term_matches(search_term, key):
                    return str(value)

        elif isinstance(glossary, list):
            for item in glossary:
                if isinstance(item, dict):
                    name = item.get("term", item.get("название", ""))
                    definition = item.get(
                        "definition",
                        item.get("определение", "")
                    )

                    if _term_matches(search_term, name):
                        return str(definition)

        return f"Термин «{term}» не найден в глоссарии."

    except (json.JSONDecodeError, OSError) as error:
        return f"Ошибка чтения глоссария: {error}"


def read_notes(filename):
    """Читает заметку из папки notes."""

    filename = Path(filename).name

    if not filename.endswith(".txt"):
        filename += ".txt"

    note_path = NOTES_DIR / filename

    if not note_path.exists():
        return f"Заметка «{filename}» не найдена."

    try:
        with open(note_path, "r", encoding="utf-8") as file:
            return file.read()

    except OSError as error:
        return f"Ошибка чтения заметки: {error}"
