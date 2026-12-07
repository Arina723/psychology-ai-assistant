import difflib
import json
import os
import re
import requests
from pathlib import Path

from tools import add_numbers, lookup_glossary, read_notes
from rag_core import load_index, build_bm25_index, find_relevant_chunks


# ------------------------------
# Настройки
# ------------------------------
# URL Ollama берём из переменной окружения (локально — localhost).
# На Streamlit Cloud переменная не задана, но приложение и так уходит
# в демо-режим из-за недоступности Ollama — здесь просто страховка.
OLLAMA_BASE = os.environ.get("OLLAMA_URL", "http://localhost:11434")
OLLAMA_URL = f"{OLLAMA_BASE}/api/chat"
TIMEOUT = 1800
BASE_DIR = Path(__file__).resolve().parent
GLOSSARY_PATH = BASE_DIR / "glossary.json"

NUM_CTX = 4096

ANSWER_TOKENS = 600
CRITIC_TOKENS = 400
CORRECTOR_TOKENS = 650
JUDGE_TOKENS = 350

CHECK_SOURCE_CHARS = 3000

_rag_data = None

NUM_CTX = 4096

ANSWER_TOKENS = 600
CRITIC_TOKENS = 400
CORRECTOR_TOKENS = 650
JUDGE_TOKENS = 350

CHECK_SOURCE_CHARS = 3000

_rag_data = None


# ------------------------------
# Терминология
# ------------------------------
# Оставляем только позитивный список правильных терминов.
# Список "недопустимых" названий убран, чтобы модель не пыталась
# найти эти слова там, где их нет.
TERMINOLOGY_NOTE = """
Эталонная терминология модели рабочей памяти Бэддели и Хитча.
Используй и проверяй именно эти названия:
- «фонологическая петля» (phonological loop) — хранение и повторение речевой
  и акустической информации; допустимый синоним — «артикуляционная петля»;
- «визуально-пространственный блокнот» (visuospatial sketchpad) — хранение
  и обработка зрительных и пространственных образов;
- «центральный исполнитель» (central executive) — управляет вниманием;
  координирует работу фонологической петли и визуально-пространственного
  блокнота; контролирует и распределяет когнитивные ресурсы. Его функции
  нельзя путать с функциями эпизодического буфера;
- «эпизодический буфер» (episodic buffer) — добавлен Аланом Бэддели
  в 2000 году; объединяет информацию из разных подсистем и долговременной памяти.

Описанные выше положения модели Бэддели правильны: не называй их
фактическими ошибками.
"""

WRONG_TERM_PATTERNS = (
    (r"фонетическ\w+\s+петл\w*", "фонологическая петля"),
    (r"фонологическ\w+\s+(?:цикл|контур|кольц|круг)\w*", "фонологическая петля"),
    (
        r"(?:визуальн|зрительн)\w*[-\s]пространственн\w+\s+"
        r"(?:наброс|эскиз|скетч)\w*",
        "визуально-пространственный блокнот",
    ),
    (
        r"центральн\w+\s+(?:администратор|контролёр|контролер|контроллер|"
        r"менеджер|координатор)\w*",
        "центральный исполнитель",
    ),
    (r"эпизодическ\w+\s+(?:блокнот|петл|исполнител)\w*", "эпизодический буфер"),
)


# ------------------------------
# Работа с моделью
# ------------------------------
def trim_to_last_sentence(text):
    """Обрезает текст по последнему законченному предложению."""
    match = re.match(r"^(.*[.!?…][»\"”)]?)(?=\s|$)", text, flags=re.DOTALL)
    if match and len(match.group(1)) >= len(text) * 0.4:
        return match.group(1).strip()
    return text


def call_model(
    messages,
    model,
    temperature=0.2,
    num_predict=ANSWER_TOKENS,
    finish_sentence=False,
    force_json=False,
):
    """Отправляет запрос в Ollama и возвращает текст ответа."""
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "keep_alive": "10m",
        "options": {
            "temperature": temperature,
            "num_predict": num_predict,
            "num_ctx": NUM_CTX,
        },
    }

    if force_json:
        payload["format"] = "json"

    try:
        response = requests.post(
            OLLAMA_URL,
            json=payload,
            timeout=TIMEOUT,
        )
        response.raise_for_status()

        data = response.json()
        content = data["message"]["content"].strip()

        if not content:
            raise RuntimeError("Модель вернула пустой ответ.")

        if finish_sentence and data.get("done_reason") == "length":
            content = trim_to_last_sentence(content)

        return content

    except requests.exceptions.Timeout:
        raise RuntimeError(
            "Модель слишком долго отвечает. Попробуйте задать более короткий вопрос."
        )
    except requests.exceptions.ConnectionError:
        raise RuntimeError(
            "Не удалось подключиться к Ollama. Проверьте, запущена ли Ollama."
        )
    except requests.exceptions.HTTPError as error:
        raise RuntimeError(f"Ошибка Ollama: {error}")
    except (KeyError, ValueError):
        raise RuntimeError("Ollama вернула ответ в неизвестном формате.")


# ------------------------------
# Глоссарий
# ------------------------------
def find_glossary_term(question):
    """Находит термин из глоссария, если он упомянут в вопросе."""
    try:
        with open(GLOSSARY_PATH, "r", encoding="utf-8") as file:
            glossary = json.load(file)

        if isinstance(glossary, dict):
            terms = list(glossary.keys())
        elif isinstance(glossary, list):
            terms = [
                item.get("term", item.get("название", ""))
                for item in glossary
                if isinstance(item, dict)
            ]
        else:
            return None

    except (OSError, json.JSONDecodeError):
        return None

    question_lower = str(question).casefold()
    terms = sorted(
        [str(term).strip() for term in terms if str(term).strip()],
        key=len,
        reverse=True,
    )

    for term in terms:
        term_lower = term.casefold()
        pattern = r"(?<!\w)" + re.escape(term_lower) + r"(?!\w)"

        if re.search(pattern, question_lower):
            return term

        if term_lower.endswith(("ие", "ия")):
            stem = term_lower[:-2]
        elif term_lower.endswith(("ь", "я")):
            stem = term_lower[:-1]
        else:
            stem = term_lower

        if len(stem) >= 5 and stem in question_lower:
            return term

    return None


# ------------------------------
# RAG
# ------------------------------
def get_rag_context(question):
    """Находит несколько подходящих фрагментов и готовит компактный контекст."""
    global _rag_data

    try:
        if _rag_data is None:
            chunks, embeddings = load_index()
            bm25_index = build_bm25_index(chunks)
            _rag_data = (chunks, embeddings, bm25_index)

        chunks, embeddings, bm25_index = _rag_data

        results = find_relevant_chunks(
            question,
            chunks,
            embeddings,
            bm25_index,
            top_k=5,
        )

        if not results:
            return ""

        context_parts = []
        total_chars = 0
        max_total_chars = 4200

        for chunk, chunk_id, similarity in results:
            chunk_text = str(chunk).strip()
            if not chunk_text:
                continue

            lines = chunk_text.splitlines()
            source = lines[0].strip() if lines else "Источник не указан"
            short_chunk = chunk_text[:1000]

            part = (
                f"Источник: {source}\n"
                f"Фрагмент: {chunk_id + 1}\n"
                f"Текст:\n{short_chunk}"
            )

            remaining = max_total_chars - total_chars
            if remaining <= 0:
                break

            if len(part) > remaining:
                part = part[:remaining]

            context_parts.append(part)
            total_chars += len(part)

        return "\n\n".join(context_parts)

    except Exception as error:
        print(f"Ошибка RAG: {error}")
        return ""


# ------------------------------
# Агент-ответчик
# ------------------------------
def answer_agent(question, model):
    """Готовит первоначальный ответ с использованием RAG и инструментов."""
    steps = []
    tool_context = []

    rag_context = get_rag_context(question)

    if rag_context:
        steps.append({
            "type": "rag_search",
            "name": "Поиск по учебным материалам",
            "result": rag_context,
        })
        tool_context.append(
            "Фрагменты учебных материалов:\n" + rag_context
        )

    math_match = re.search(
        r"(-?\d+(?:[.,]\d+)?)\s*\+\s*(-?\d+(?:[.,]\d+)?)",
        question,
    )

    if math_match:
        a = float(math_match.group(1).replace(",", "."))
        b = float(math_match.group(2).replace(",", "."))
        result = add_numbers(a, b)

        if isinstance(result, float) and result.is_integer():
            result = int(result)

        steps.append({
            "type": "tool_call",
            "name": "add_numbers",
            "arguments": {"a": a, "b": b},
            "result": str(result),
        })
        tool_context.append(f"Результат сложения: {a} + {b} = {result}")

    term = find_glossary_term(question)

    if term:
        definition = lookup_glossary(term)
        steps.append({
            "type": "tool_call",
            "name": "lookup_glossary",
            "arguments": {"term": term},
            "result": definition,
        })
        tool_context.insert(
            0,
            f"Определение из глоссария для «{term}»: {definition}",
        )

    notes_match = re.search(
        r"(?:прочитай заметку|найди в заметках|что написано в заметке|прочитай файл)\s+(.+?)[?.!]?$",
        question.strip(),
        flags=re.IGNORECASE,
    )

    if notes_match:
        filename = notes_match.group(1).strip().strip('"«»')
        notes_result = read_notes(filename)

        steps.append({
            "type": "tool_call",
            "name": "read_notes",
            "arguments": {"filename": filename},
            "result": notes_result,
        })
        tool_context.append(
            f"Содержимое заметки «{filename}»:\n{notes_result}"
        )

    context = "\n\n".join(tool_context)

    system_prompt = """
Ты — агент-ответчик психологического AI-помощника.

Главный принцип: отвечай на основе найденных источников — определения из
глоссария и фрагментов учебных материалов. Свои знания используй только для
того, чтобы связно изложить то, что есть в источниках, а не для добавления
новых фактов.

Правила:
1. Отвечай на русском языке. Английские названия используй только в скобках,
   если они действительно помогают понять термин.
2. Сначала дай прямой ответ на вопрос пользователя.
3. Отвечай именно на заданный вопрос, не меняй его тему.
4. Если есть определение из глоссария, возьми его за основу определения.
   Затем дополни ответ фактами из фрагментов учебных материалов.
5. Из найденных фрагментов отбирай только информацию по теме вопроса.
   Нерелевантные фрагменты игнорируй.
6. Каждое утверждение должно подтверждаться источниками. Излагай своими
   словами, близко к смыслу источника, не копируй учебник целиком.
7. Не придумывай авторов, даты, термины, компоненты теорий и определения.
   Если в источниках чего-то нет, не додумывай, а прямо скажи об этом.
8. Не смешивай разные теории и классификации.
9. Если источников нет или они не по теме, скажи об этом в первом предложении
   и дай только краткий общеизвестный ответ, отметив, что он не подтверждён
   учебными материалами.
10. Используй точные русские термины (см. эталонную терминологию ниже).
11. Объём: 4–7 законченных предложений (примерно до 170 слов; при сравнении
    двух понятий — до 9). Если мысль не помещается, сократи её, но обязательно
    заверши последнее предложение.
12. Не ставь диагнозы и не выдавай предположения за факты.
13. Если пользователь просит перечислить элементы или виды, перечисляй
    только те, которые относятся к указанной теории и подтверждаются материалами.
14. Не добавляй перечисление компонентов, если пользователь просит только
    краткое определение и такое перечисление не требуется для ответа.
15. Если пользователь просит сравнить два понятия, сначала отдельно объясни
    каждое, затем укажи главное различие между ними.
16. Не подменяй сравнение простым перечислением характеристик одного понятия.
17. Если сравниваются кратковременная и рабочая память, объясни разницу так
    (если это не противоречит материалам): кратковременная память обеспечивает
    временное хранение информации, а рабочая память позволяет не только
    удерживать, но и активно обрабатывать информацию.
18. Последней строкой напиши «Источники: ...» и назови, на что ты опирался:
    «глоссарий» и/или названия из строк «Источник:». Названия бери только из
    переданных данных. Если ты не использовал источники, эту строку не пиши.
""" + TERMINOLOGY_NOTE

    user_prompt = f"""
Вопрос пользователя:
{question}

Источники (определение из глоссария и фрагменты учебных материалов):
{context if context else "Подходящие материалы и результаты инструментов не найдены."}

Подготовь законченный ответ на русском языке, опираясь на эти источники.
Ответь именно на исходный вопрос. Не упоминай внутренние этапы работы программы.
"""

    answer = call_model(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        model,
        num_predict=ANSWER_TOKENS,
        finish_sentence=True,
    )

    answer = correct_baddeley_facts(answer)

    return {
        "answer": answer,
        "steps": steps,
        "rag_context": rag_context,
    }


# ------------------------------
# Проверки модели рабочей памяти
# ------------------------------
def is_baddeley_working_memory_question(question):
    text = str(question).casefold()
    mentions_author = (
        "бэддел" in text or "baddeley" in text or "хитч" in text
    )
    mentions_working_memory = (
        "рабоч" in text or "working memory" in text
    )
    return mentions_author and mentions_working_memory


def is_working_memory_question(question):
    text = str(question).casefold()
    return "рабоч" in text or "working memory" in text


def question_asks_components(question):
    """Проверяет, просит ли пользователь назвать состав или компоненты модели."""
    text = str(question).casefold()
    markers = (
        "компонент",
        "состав",
        "элемент",
        "структур",
        "перечисли",
        "назови",
        "какие части",
        "из чего состоит",
    )
    return any(marker in text for marker in markers)


def missing_baddeley_components(text, require_episodic_buffer=False):
    """Возвращает компоненты модели, которые не обнаружены в ответе."""
    text = str(text).casefold()

    checks = {
        "фонологическая петля": re.search(
            r"(?:фонологическ|артикуляци)\w*\s+петл|phonological\s+loop",
            text,
        ),
        "визуально-пространственный блокнот": re.search(
            r"(?:визуальн|зрительн)\w*[-\s]пространственн\w*\s+блокнот"
            r"|visuospatial\s+sketchpad",
            text,
        ),
        "центральный исполнитель": re.search(
            r"центральн\w*\s+исполнител|central\s+executive",
            text,
        ),
    }

    if require_episodic_buffer:
        checks["эпизодический буфер"] = re.search(
            r"эпизодическ\w*\s+буфер|episodic\s+buffer",
            text,
        )

    return [
        name for name, found in checks.items()
        if not found
    ]


def asks_about_single_component(question):
    """True, если вопрос про один конкретный компонент модели."""
    lowered = str(question).casefold()

    composition_markers = (
        "компонент", "состав", "структур", "из чего", "какие части",
        "части модели", "элемент",
    )
    if any(marker in lowered for marker in composition_markers):
        return False

    component_patterns = (
        r"центральн\w*\s+исполнител",
        r"(?:фонологическ|артикуляци)\w*\s+петл",
        r"(?:визуальн|зрительн)\w*[-\s]пространственн\w*\s+блокнот",
        r"эпизодическ\w*\s+буфер",
    )
    return any(re.search(pattern, lowered) for pattern in component_patterns)


def check_baddeley_components(question, text):
    """Если пользователь просил назвать компоненты модели Бэддели и Хитча,
    возвращает список компонентов, которых нет в тексте. Иначе — пустой список."""
    if not (
        is_baddeley_working_memory_question(question)
        and question_asks_components(question)
    ):
        return []

    if asks_about_single_component(question):
        return []

    lowered = str(question).casefold()
    asks_updated_model = (
        "обновл" in lowered
        or "2000" in lowered
        or "2001" in lowered
        or bool(re.search(r"эпизодическ\w*\s+буфер", lowered))
    )

    return missing_baddeley_components(
        text,
        require_episodic_buffer=asks_updated_model,
    )


def find_wrong_terms(text):
    """Находит неточные названия терминов и подсказывает правильные."""
    lowered = str(text).casefold()
    found = []

    for pattern, correct in WRONG_TERM_PATTERNS:
        for match in re.finditer(pattern, lowered):
            item = f"«{match.group(0)}» — правильно: «{correct}»"
            if item not in found:
                found.append(item)

    return found


def correct_baddeley_facts(text):
    """Исправляет известные ошибки в названиях компонентов и авторстве модели."""
    text = str(text)

    for old in (
        r"Аланом\s+Бэддели\s+и\s+(?:Грэмом\s+)?Хитчем\s+в\s+2000\s+году",
        r"Бэддели\s+и\s+(?:Грэмом\s+)?Хитчем\s+в\s+2000\s+году",
    ):
        text = re.sub(
            old, "Аланом Бэддели в 2000 году", text, flags=re.IGNORECASE
        )

    text = re.sub(
        r"из разных подсистем рабочей памяти и эпизодического буфера",
        "из разных подсистем рабочей памяти и долговременной памяти",
        text,
        flags=re.IGNORECASE,
    )

    text = re.sub(r"\b([Фф]он)етическ(\w*\s+петл)", r"\1ологическ\2", text)

    def fix_sketchpad(match):
        prefix, noun = match.group(1), match.group(2).casefold()

        if noun == "набросок":
            ending = ""
        elif noun.startswith("наброск"):
            ending = noun[len("наброск"):]
        else:
            ending = noun[len("эскиз"):]

        if ending not in ("", "а", "у", "ом", "е"):
            return match.group(0)

        return prefix + "блокнот" + ending

    text = re.sub(
        r"((?:визуальн|зрительн)\w*[-\s]пространственн\w+\s+)"
        r"(набросок|наброск\w+|эскиз\w*)",
        fix_sketchpad,
        text,
        flags=re.IGNORECASE,
    )

    def fix_truncated_sketchpad(match):
        prefix = match.group(1)
        tail = match.group(2).casefold()

        if tail.startswith("блокнот"):
            return match.group(0)

        if tail == "блок":
            ending = "нот"
        elif tail == "блока":
            ending = "нота"
        elif tail == "блоку":
            ending = "ноту"
        elif tail == "блоком":
            ending = "нотом"
        elif tail == "блоке":
            ending = "ноте"
        else:
            return match.group(0)

        return prefix + "блок" + ending

    text = re.sub(
        r"((?:визуальн|зрительн)\w*[-\s]пространственн\w*\s+)"
        r"(блок\w*)",
        fix_truncated_sketchpad,
        text,
        flags=re.IGNORECASE,
    )

    executive_endings = {"": "ь", "а": "я", "у": "ю", "ом": "ем", "е": "е"}
    wrong_nouns = (
        "администратор", "контролёр", "контролер",
        "контроллер", "менеджер", "координатор",
    )

    def fix_executive(match):
        prefix, noun = match.group(1), match.group(2).casefold()

        for stem in wrong_nouns:
            if noun.startswith(stem):
                new_ending = executive_endings.get(noun[len(stem):])
                if new_ending is None:
                    return match.group(0)
                return prefix + "исполнител" + new_ending

        return match.group(0)

    text = re.sub(
        r"(центральн\w+\s+)"
        r"(администратор\w*|контролёр\w*|контролер\w*|"
        r"контроллер\w*|менеджер\w*|координатор\w*)",
        fix_executive,
        text,
        flags=re.IGNORECASE,
    )

    return text


def looks_truncated(text):
    """Грубо определяет, оборван ли ответ на полуслове."""
    lines = [line.strip() for line in str(text).strip().splitlines() if line.strip()]

    while lines and lines[-1].casefold().startswith("источник"):
        lines.pop()

    if not lines:
        return False

    last = lines[-1]
    return len(last) > 20 and not last.endswith(
        (".", "!", "?", "…", "»", ")", '"', "”")
    )


def is_no_problems(critique):
    """True, если критик написал только «Проблем не найдено»."""
    return bool(
        re.fullmatch(
            r"\s*Проблем не найдено[.!]?\s*",
            str(critique),
            flags=re.IGNORECASE,
        )
    )


def shorten_sources(text, limit=CHECK_SOURCE_CHARS):
    """Сокращает материалы для проверяющих агентов."""
    text = str(text or "")
    return text if len(text) <= limit else text[:limit]


def get_glossary_context(question):
    """Готовит блок с определением из глоссария для проверяющих агентов."""
    term = find_glossary_term(question)

    if term:
        definition = lookup_glossary(term)
        return (
            f"Термин: {term}\n"
            f"Определение из глоссария: {definition}"
        )

    return "Термин из глоссария в вопросе не найден."


# ------------------------------
# Агент-критик
# ------------------------------
def critic_agent(question, answer, model, rag_context=""):
    """Ищет в ответе фактические ошибки, неверные термины и пропуски."""
    glossary_context = get_glossary_context(question)
    sources = shorten_sources(rag_context)

    system_prompt = """
Ты — строгий агент-критик психологического AI-помощника.
Отвечай только на русском языке.

Твоя задача — найти ошибки в первоначальном ответе, а не написать новый.

Как проверять:
1. Разбей ответ на отдельные утверждения и проверь каждое по определению из
   глоссария и по учебным материалам. Если их недостаточно — по общепринятым
   научным знаниям.
2. Фактические ошибки: неверные имена, даты, определения и функции;
   компонент приписан не той теории или не тому автору; смешение теорий.
3. Неверные термины: сверь каждый психологический термин с эталонной
   терминологией ниже и с глоссарием. Неточный перевод, выдуманный или
   подменённый термин — это ошибка, даже если смысл понятен.
4. Пропуски: нет ли того, что пользователь прямо запросил (например,
   названных им компонентов или видов).
5. Неподтверждённые утверждения: есть ли в ответе факты, которых нет ни
   в материалах, ни в общеизвестных данных.
6. Обрыв: заканчивается ли ответ на полуслове или незавершённой мыслью.

Не делай следующее:
- не меняй тему вопроса;
- не требуй лишних подробностей, которых пользователь не просил;
- не считай нерелевантный фрагмент учебника доказательством ошибки;
- не цитируй большие куски источника;
- не переписывай ответ целиком;
- не придумывай ошибки ради того, чтобы критика выглядела полезной;
- не называй правильное утверждение фактической ошибкой; если информация
  соответствует учебным материалам, не критикуй её;
- не противоречь сам себе: если ты признаёшь утверждение правильным,
  не включай его в список ошибок.

Факты о модели Бэддели, которые нужно считать верными:
- Базовая модель 1974 года (Бэддели и Хитч) состоит из трёх компонентов:
  фонологическая петля, визуально-пространственный блокнот, центральный исполнитель.
- Эпизодический буфер добавлен позже — в 2000 году — только Аланом Бэддели.
  Если в ответе написано «эпизодический буфер, добавленный Аланом Бэддели
  в 2000 году», это правильно. Не считай это ошибкой.
- Эпизодический буфер объединяет информацию из разных подсистем рабочей памяти
  и долговременной памяти. Если это написано именно про эпизодический буфер,
  это правильно. Не приписывай эту функцию визуально-пространственному блокноту.

Если ты не уверен, что в ответе есть ошибка, — не пиши замечание.
Лучше пропустить спорное утверждение, чем придумать ошибку, которой нет.

Формат результата:
Если ошибок нет — напиши точно: «Проблем не найдено» (и ничего больше).
Если есть хотя бы одна ошибка, не пиши «Проблем не найдено», а выведи
нумерованный список. Каждое замечание — по схеме:
N. Тип (фактическая ошибка / неверный термин / пропуск / неподтверждённое
утверждение / обрыв). Неверный фрагмент из ответа (коротко, до 15 слов).
Почему это неверно. Как правильно.
""" + TERMINOLOGY_NOTE

    user_prompt = f"""
Исходный вопрос:
{question}

Первоначальный ответ:
{answer}

Информация из глоссария:
{glossary_context}

Учебные материалы:
{sources if sources else "Подходящие учебные материалы не найдены."}

Проведи проверку только относительно исходного вопроса.
Найди фактические ошибки и неверные термины. Верни результат на русском языке.
"""

    critique = call_model(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        model,
        temperature=0.1,
        num_predict=CRITIC_TOKENS,
        finish_sentence=True,
    )

    extras = []

    wrong_terms = find_wrong_terms(answer)
    if wrong_terms:
        extras.append(
            "неверно названы термины: " + "; ".join(wrong_terms) + "."
        )

    missing = check_baddeley_components(question, answer)
    if missing:
        extras.append(
            "в ответе не обнаружены или неточно названы следующие "
            "компоненты: " + ", ".join(missing) + "."
        )

    if looks_truncated(answer):
        extras.append("ответ оборван на полуслове, его нужно завершить.")

    if extras:
        addition = "Дополнительная проверка: " + " ".join(extras)

        if is_no_problems(critique):
            critique = addition
        else:
            critique = critique.rstrip() + "\n\n" + addition

    return critique


# ------------------------------
# Агент-корректор
# ------------------------------
def corrector_agent(question, answer, critique, model, rag_context=""):
    """Исправляет ответ по замечаниям критика, не меняя исходный вопрос."""
    if not str(critique).strip() or is_no_problems(critique):
        return answer

    glossary_context = get_glossary_context(question)
    sources = shorten_sources(rag_context)

    system_prompt = """
Ты — агент-корректор психологического AI-помощника.

Твоя задача — ИСПРАВИТЬ первоначальный ответ по замечаниям критика,
а не повторить его. Ты возвращаешь новую, исправленную версию.

Порядок работы:
1. Прочитай каждое замечание критика и проверь его по определению из
   глоссария и учебным материалам.
2. Если замечание обосновано, внеси исправление в текст: замени неверное
   утверждение, поставь правильный термин, добавь пропущенное, допиши
   оборванную мысль. Неверные фразы из первоначального ответа не должны
   остаться в итоговом ответе.
3. Если замечание не относится к вопросу или противоречит материалам,
   не применяй его.
4. Правильные части первоначального ответа сохрани.

Правила:
1. Пиши только на русском языке. Английские названия — только в скобках.
2. Не меняй тему и смысл исходного вопроса.
3. Не добавляй неподтверждённые факты, новые классификации и лишние темы.
4. Не включай в ответ комментарии критика и описание процесса исправления.
5. Не копируй фрагменты учебника на английском языке.
6. Если информации недостаточно, честно укажи это.
7. Не превращай просьбу дать определение в перечисление функций,
   если пользователь этого не просил.
8. Используй точные русские термины (см. эталонную терминологию ниже).
9. Объём: 4–8 законченных предложений (примерно до 190 слов). Обязательно
   заверши последнее предложение.
10. Если в первоначальном ответе была строка «Источники: ...», сохрани её
    (обнови, если состав источников изменился).
11. Не принимай замечания критика автоматически. Каждое замечание проверяй
    по исходному ответу и учебным материалам.
12. Если замечание критика неверное, игнорируй его. Не изменяй правильные
    факты, термины и даты.
13. Не добавляй утверждения, которых нет в учебных материалах.
14. Не повторяй одинаковые объяснения.
15. Не добавляй в ответ пояснения о том, какие ошибки были исправлены.
16. Сохраняй правильные части исходного ответа.

Выведи только итоговый ответ пользователю.
""" + TERMINOLOGY_NOTE

    user_prompt = f"""
Исходный вопрос:
{question}

Первоначальный ответ:
{answer}

Замечания критика:
{critique}

Информация из глоссария:
{glossary_context}

Учебные материалы:
{sources if sources else "Подходящие учебные материалы не найдены."}

Исправь первоначальный ответ по обоснованным замечаниям и верни
исправленный ответ целиком. Ответ должен ответить на исходный вопрос.
"""

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    corrected = call_model(
        messages,
        model,
        temperature=0.1,
        num_predict=CORRECTOR_TOKENS,
        finish_sentence=True,
    )

    if "Дополнительная проверка" in str(critique) and is_almost_same(
        answer, corrected
    ):
        retry_messages = messages + [
            {"role": "assistant", "content": corrected},
            {
                "role": "user",
                "content": (
                    "Ты вернул практически тот же текст, но критик нашёл "
                    "ошибки. Перепиши ответ, обязательно исправив все "
                    "обоснованные замечания:\n"
                    f"{critique}\n\n"
                    "Выведи только исправленный ответ."
                ),
            },
        ]

        corrected = call_model(
            retry_messages,
            model,
            temperature=0.2,
            num_predict=CORRECTOR_TOKENS,
            finish_sentence=True,
        )

    corrected = correct_baddeley_facts(corrected)

    missing = check_baddeley_components(question, corrected)

    if missing:
        corrected = corrected.rstrip()
        corrected += (
            "\n\nОбрати внимание: в ответе не удалось обнаружить "
            "следующие компоненты модели: "
            + ", ".join(missing)
            + ". Их нужно проверить по учебному материалу."
        )

    wrong_terms = find_wrong_terms(corrected)

    if wrong_terms:
        corrected = corrected.rstrip()
        corrected += (
            "\n\nУточнение терминов: " + "; ".join(wrong_terms) + "."
        )

    return corrected


def is_almost_same(first, second, threshold=0.90):
    """Проверяет, что два текста практически не отличаются."""
    a = " ".join(str(first).split()).casefold()
    b = " ".join(str(second).split()).casefold()
    return difflib.SequenceMatcher(None, a, b).ratio() >= threshold


# ------------------------------
# Агент-судья
# ------------------------------
def apply_score_caps(question, final_answer, result):
    """Жёстко ограничивает оценку, если автоматические проверки нашли проблемы."""
    if not result.get("score"):
        return result

    caps = []

    wrong_terms = find_wrong_terms(final_answer)
    if wrong_terms:
        caps.append((6, "неверно названы термины: " + "; ".join(wrong_terms)))

    missing = check_baddeley_components(question, final_answer)
    if missing:
        caps.append((6, "не названы компоненты: " + ", ".join(missing)))

    if looks_truncated(final_answer):
        caps.append((5, "ответ оборван на полуслове"))

    if not caps:
        return result

    limit = min(cap for cap, _ in caps)

    if result["score"] > limit:
        result["score"] = limit
        result["reason"] = (
            str(result["reason"]).rstrip()
            + " Оценка ограничена автоматической проверкой: "
            + "; ".join(text for _, text in caps)
            + "."
        )

    return result


def judge_agent(question, answer, final_answer, model, rag_context=None):
    """Строго оценивает итоговый ответ по шкале от 1 до 10."""
    if rag_context is None:
        rag_context = get_rag_context(question)

    glossary_context = get_glossary_context(question)
    sources = shorten_sources(rag_context)

    system_prompt = """
Ты — строгий агент-судья психологического AI-помощника.

Оцени ИТОГОВЫЙ ответ относительно исходного вопроса по шкале от 1 до 10.
Будь требовательным: ты проверяешь ответ, а не защищаешь его. Начни с 10
баллов и вычитай за каждый недостаток.

Критерии (в сумме 10 баллов):
- соответствие исходному вопросу — до 2 баллов;
- фактическая правильность — до 3 баллов;
- точность терминов — до 2 баллов;
- полнота (есть всё, что пользователь прямо запросил) — до 2 баллов;
- законченность и понятность — до 1 балла.

Обязательные ограничения оценки:
- любая фактическая ошибка — не выше 6; грубая ошибка (компонент приписан
  не той теории, неверный автор или дата) — не выше 4;
- неверный или неточный термин — минус 2 за каждый (например, «фонетическая
  петля» вместо «фонологическая петля»);
- не названа часть того, что пользователь прямо просил, — не выше 6;
- выдуманные утверждения, которых нет ни в материалах, ни в достоверных
  научных сведениях, или противоречащие им — минус 1–2;
- отсутствие упоминания источников (строки «Источники») само по себе
  не является ошибкой;
- если материалы не содержат нужного определения, а ответ при этом
  научно верен, не снижай оценку только за отсутствие опоры;
- не требуй упоминания эпизодического буфера, если вопрос не касается
  состава модели или самого эпизодического буфера;
- не снижай оценку за отсутствие информации, которую пользователь
  не запрашивал;
- текст оборван на полуслове или мысль не закончена — не выше 5;
- ответ не по теме вопроса — от 1 до 3;
- 9–10 ставь только если нет ни одного замечания по фактам, терминам
  и полноте; 10 — только для безупречного ответа;
- при сомнении выбирай меньшую оценку.

Эпизодический буфер был добавлен Аланом Бэддели в 2000 году.
Он объединяет информацию из разных подсистем рабочей памяти
и долговременной памяти.
Не считай это утверждение ошибкой.
Не утверждай, что эпизодический буфер объединяет информацию сам с собой.

Перед выставлением оценки проверь факты по учебным материалам.
Не доверяй автоматически замечаниям критика.

Сверяй факты и термины с глоссарием, учебными материалами и эталонной
терминологией ниже. Не ставь высокую оценку за уверенный тон или объём.
Если ответ краткий, но точный и полный, не снижай оценку за краткость.

Верни только корректный JSON следующего формата:
{"score": 8, "reason": "Краткое обоснование оценки"}

Не используй Markdown, блоки кода и текст за пределами JSON.
Оценка должна быть целым числом от 1 до 10.
Причина — на русском языке; назови конкретные ошибки или напиши, что их нет.
""" + TERMINOLOGY_NOTE

    user_prompt = f"""
Исходный вопрос:
{question}

Информация из глоссария:
{glossary_context}

Учебные материалы:
{sources if sources else "Подходящие учебные материалы не найдены."}

Первоначальный ответ:
{answer}

Итоговый ответ:
{final_answer}

Оцени именно итоговый ответ относительно исходного вопроса.
Проверь факты и термины по источникам выше.
"""

    raw_result = call_model(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        model,
        temperature=0,
        num_predict=JUDGE_TOKENS,
        force_json=True,
    )

    decoder = json.JSONDecoder()
    candidates = [raw_result.strip()]

    brace_position = raw_result.find("{")
    if brace_position >= 0:
        candidates.append(raw_result[brace_position:])

    data = None

    for candidate in candidates:
        try:
            parsed, _ = decoder.raw_decode(candidate)
            if isinstance(parsed, dict):
                data = parsed
                break
        except json.JSONDecodeError:
            continue

    if data is None:
        score_match = re.search(
            r'"score"\s*:\s*(10|[1-9])',
            raw_result,
        )

        if score_match:
            reason_match = re.search(
                r'"reason"\s*:\s*"([^"]*)',
                raw_result,
            )

            reason = reason_match.group(1).strip() if reason_match else ""

            if not reason:
                reason = "Судья вернул некорректный JSON. Оценка извлечена из ответа."

            return apply_score_caps(question, final_answer, {
                "score": int(score_match.group(1)),
                "reason": reason,
            })

        return {
            "score": 0,
            "reason": (
                "Не удалось разобрать оценку судьи: "
                + raw_result[:500]
            ),
        }

    try:
        score = int(data.get("score", 0))
    except (ValueError, TypeError):
        score = 0

    if not 1 <= score <= 10:
        return {
            "score": 0,
            "reason": "Судья вернул оценку вне диапазона от 1 до 10.",
        }

    return apply_score_caps(question, final_answer, {
        "score": score,
        "reason": str(data.get("reason", "Причина не указана")),
    })
