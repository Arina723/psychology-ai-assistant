
import json
import re
import requests
from pathlib import Path

from tools import add_numbers, lookup_glossary, read_notes


# ==========================================
# НАСТРОЙКИ
# ==========================================

OLLAMA_URL = "http://localhost:11434/api/chat"
TIMEOUT = 900

BASE_DIR = Path(__file__).parent
GLOSSARY_PATH = BASE_DIR / "glossary.json"


# ==========================================
# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# ==========================================

   
def call_model(messages, model, temperature=0.2, num_predict=120):
    """Отправляет запрос языковой модели в Ollama."""

    try:
        # Ограничиваем объём истории для ускорения ответа.
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": model,
                "messages": messages,
                "stream": False,
                "keep_alive": "10m",
                "options": {
                    "temperature": temperature,
                    "num_predict": num_predict,
                    "num_ctx": 1024
                }
            },
            timeout=900
        )

        response.raise_for_status()
        data = response.json()

        return data["message"]["content"].strip()

    except requests.exceptions.Timeout:
        raise RuntimeError(
            "Модель слишком долго отвечает. "
            "Попробуйте задать более короткий вопрос."
        )

    except requests.exceptions.ConnectionError:
        raise RuntimeError(
            "Не удалось подключиться к Ollama. "
            "Проверьте, запущена ли Ollama."
        )

    except requests.exceptions.HTTPError as error:
        raise RuntimeError(f"Ошибка Ollama: {error}")

    except (KeyError, ValueError):
        raise RuntimeError(
            "Ollama вернула ответ в неизвестном формате."
        )



def find_glossary_term(question):
    """Находит термин в глоссарии, учитывая некоторые формы слова."""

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

    question_lower = question.casefold()
    terms = sorted(terms, key=len, reverse=True)

    for term in terms:
        term_lower = str(term).casefold()

        # Сначала ищем точное совпадение.
        pattern = (
            r"(?<!\w)"
            + re.escape(term_lower)
            + r"(?!\w)"
        )

        if re.search(pattern, question_lower):
            return term

        # Затем проверяем основу слова.
        if term_lower.endswith(("ие", "ия")):
            stem = term_lower[:-2]
        elif term_lower.endswith(("ь", "я")):
            stem = term_lower[:-1]
        else:
            stem = term_lower

        if len(stem) >= 5 and stem in question_lower:
            return term

    return None


# ==========================================
# АГЕНТ-ОТВЕТЧИК
# ==========================================

def answer_agent(question, model):
    """Формирует ответ и использует инструменты."""

    steps = []
    tool_context = []

    # Проверка арифметического выражения.
    math_match = re.search(
        r"(-?\d+(?:[.,]\d+)?)\s*\+\s*(-?\d+(?:[.,]\d+)?)",
        question
    )

    if math_match:
        a = float(math_match.group(1).replace(",", "."))
        b = float(math_match.group(2).replace(",", "."))

        result = add_numbers(a, b)

        if result.is_integer():
            result = int(result)

        steps.append({
            "type": "tool_call",
            "name": "add_numbers",
            "arguments": {"a": a, "b": b},
            "result": str(result)
        })

        tool_context.append(
            f"Результат сложения: {a} + {b} = {result}"
        )

    # Поиск термина в глоссарии.
    term = find_glossary_term(question)

    if term:
        definition = lookup_glossary(term)

        steps.append({
            "type": "tool_call",
            "name": "lookup_glossary",
            "arguments": {"term": term},
            "result": definition
        })

        tool_context.append(
            f"Определение из глоссария для «{term}»: {definition}"
        )

    # Чтение заметок.
    notes_match = re.search(
        r"(?:прочитай заметку|найди в заметках|"
        r"что написано в заметке|прочитай файл)\s+(.+?)[?.!]?$",
        question.strip(),
        flags=re.IGNORECASE
    )

    if notes_match:
        filename = (
            notes_match.group(1)
            .strip()
            .strip('"«»')
        )

        notes_result = read_notes(filename)

        steps.append({
            "type": "tool_call",
            "name": "read_notes",
            "arguments": {"filename": filename},
            "result": notes_result
        })

        tool_context.append(
            f"Содержимое заметки «{filename}»: {notes_result}"
        )

    context = "\n".join(tool_context)

    system_prompt = """
Ты — агент-ответчик психологического AI-помощника.

Отвечай на русском языке простыми и понятными словами.
Используй корректные психологические определения.
Учитывай информацию из переданных инструментов.
Если дано определение из глоссария, опирайся на него.
Не придумывай результаты вычислений.
Не ставь диагнозы.
Не выдавай предположения за факты.
Если пользователь просит пример, приведи понятный пример.
"""

    user_prompt = f"""
Вопрос пользователя:

{question}

Результаты работы инструментов:

{context if context else "Инструменты не использовались."}

Составь полезный и понятный ответ.
"""

    answer = call_model(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        model,
        num_predict=300
    )

    return {
        "answer": answer,
        "steps": steps
    }


# ==========================================
# АГЕНТ-КРИТИК
# ==========================================

def critic_agent(question, answer, model):
    """Проверяет ответ и сверяет его с глоссарием."""

    term = find_glossary_term(question)

    if term:
        definition = lookup_glossary(term)

        glossary_context = (
            f"Термин: {term}\n"
            f"Определение из глоссария: {definition}"
        )
    else:
        glossary_context = (
            "Термин из глоссария в вопросе не найден."
        )

    system_prompt = """
Ты — агент-критик психологического AI-помощника.

Проверь:
1. Правильно ли ответ отвечает на вопрос.
2. Нет ли психологических и фактических ошибок.
3. Правильно ли объяснены понятия.
4. Соответствуют ли определения информации из глоссария.
5. Понятно ли написан ответ.

Если в вопросе есть термин из глоссария,
сравни определение в ответе с предоставленным определением.

Не считай ответ ошибочным только из-за других слов,
если смысл определения совпадает.

Если серьёзных проблем нет, напиши точно:
«Проблем не найдено».

Если проблемы есть, перечисли их конкретно.
Не переписывай весь ответ.
Не придумывай ошибки.
Отвечай на русском языке.
"""

    user_prompt = f"""
Вопрос пользователя:

{question}

Ответ агента:

{answer}

Информация из глоссария:

{glossary_context}

Проведи проверку ответа.
"""

    return call_model(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        model,
        num_predict=180
    )


# ==========================================
# АГЕНТ-КОРРЕКТОР
# ==========================================

def corrector_agent(question, answer, critique, model):
    """Исправляет замечания критика."""

    # Если проблем нет, возвращаем ответ без изменений.
    if re.fullmatch(
        r"\s*Проблем не найдено[.!]?\s*",
        critique,
        flags=re.IGNORECASE
    ):
        return answer

    system_prompt = """
Ты — агент-корректор психологического AI-помощника.

Учитывай замечания критика.
Исправляй реальные ошибки и неточности.
Сохраняй правильную информацию.
Не добавляй неподтверждённые факты.
Используй информацию из глоссария, если она предоставлена.
Не меняй смысл правильных утверждений.
Пиши простым русским языком.
Выведи только готовый ответ.
"""

    user_prompt = f"""
Вопрос пользователя:

{question}

Первоначальный ответ:

{answer}

Замечания критика:

{critique}

Исправь реальные ошибки и подготовь итоговый ответ.
"""

    return call_model(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        model,
        num_predict=300
    )


# ==========================================
# АГЕНТ-СУДЬЯ
# ==========================================

def judge_agent(question, answer, final_answer, model):
    """Оценивает итоговый ответ по шкале от 1 до 10."""

    system_prompt = """
Ты — агент-судья психологического AI-помощника.

Оцени правильность, полноту и понятность ответа,
а также его соответствие вопросу.

Верни результат строго в формате JSON:

{
    "score": 8,
    "reason": "Краткое объяснение оценки"
}

Оценка должна быть целым числом от 1 до 10.
Не добавляй текст до или после JSON.
"""

    user_prompt = f"""
Вопрос пользователя:

{question}

Первоначальный ответ:

{answer}

Итоговый ответ:

{final_answer}

Оцени итоговый ответ.
"""

    raw_result = call_model(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        model,
        temperature=0,
        num_predict=150
    )

    try:
        json_match = re.search(
            r"\{.*\}",
            raw_result,
            flags=re.DOTALL
        )

        if not json_match:
            raise ValueError("JSON не найден")

        data = json.loads(json_match.group(0))
        score = int(data["score"])

        if score < 1 or score > 10:
            raise ValueError("Оценка должна быть от 1 до 10")

        return {
            "score": score,
            "reason": str(
                data.get("reason", "Причина не указана")
            )
        }

    except (
        ValueError,
        KeyError,
        TypeError,
        json.JSONDecodeError
    ):
        return {
            "score": 0,
            "reason": raw_result
        }

