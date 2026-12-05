
import os
import json
import requests


# Адрес локального сервера Ollama
OLLAMA_URL = "http://localhost:11434/api/chat"

# Путь к глоссарию рядом с файлами проекта
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
GLOSSARY_PATH = os.path.join(BASE_DIR, "glossary.json")

# Здесь будет храниться загруженный глоссарий
GLOSSARY_DATA = None


def set_glossary_data(data):
    """Передаёт загруженный глоссарий в логику агента."""
    global GLOSSARY_DATA
    GLOSSARY_DATA = data


# Инструмент сложения двух чисел
def add_numbers(a: float, b: float) -> float:
    """Складывает два числа."""
    return a + b


# Инструмент поиска психологического термина
def lookup_glossary(term: str) -> str:
    """Ищет термин в файле glossary.json."""

    if GLOSSARY_DATA is not None:
        glossary = GLOSSARY_DATA
    else:
        if not os.path.exists(GLOSSARY_PATH):
            return "Файл glossary.json не найден."

        try:
            with open(GLOSSARY_PATH, "r", encoding="utf-8") as file:
                glossary = json.load(file)
        except Exception as error:
            return f"Ошибка чтения глоссария: {error}"

    term_lower = term.lower().strip()

    if isinstance(glossary, dict):
        for key, value in glossary.items():
            if term_lower in str(key).lower():
                return f"{key}: {value}"

        for key, value in glossary.items():
            if isinstance(value, str) and term_lower in value.lower():
                return f"{key}: {value}"

    return f"Термин «{term}» не найден в глоссарии."


# Описание инструментов для Ollama
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "add_numbers",
            "description": "Складывает два числа",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {
                        "type": "number",
                        "description": "Первое число"
                    },
                    "b": {
                        "type": "number",
                        "description": "Второе число"
                    }
                },
                "required": ["a", "b"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "lookup_glossary",
            "description": "Ищет психологический термин в глоссарии",
            "parameters": {
                "type": "object",
                "properties": {
                    "term": {
                        "type": "string",
                        "description": "Психологический термин"
                    }
                },
                "required": ["term"]
            }
        }
    }
]


# Проверяем аргументы перед запуском инструмента
def validate_tool_args(name, args):

    if not isinstance(args, dict):
        return {}, "Аргументы должны быть словарём."

    if name == "add_numbers":

        if "a" not in args or "b" not in args:
            return {}, "Необходимо указать оба числа: a и b."

        converted = {}

        for key in ["a", "b"]:
            value = args[key]

            if isinstance(value, bool):
                return {}, f"Аргумент {key} должен быть числом."

            if isinstance(value, str):
                try:
                    value = float(value.strip())
                except ValueError:
                    return {}, f"Аргумент {key} не является числом."

            if not isinstance(value, (int, float)):
                return {}, f"Аргумент {key} должен быть числом."

            converted[key] = value

        return converted, None

    elif name == "lookup_glossary":

        term = args.get("term")

        if not isinstance(term, str) or not term.strip():
            return {}, "Необходимо указать непустой термин."

        return {"term": term.strip()}, None

    else:
        return {}, f"Инструмент {name} не существует."


# Один запрос к Ollama
def call_model(messages, tools, model, temperature=0.2):

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": model,
            "messages": messages,
            "tools": tools,
            "stream": False,
            "options": {
                "temperature": temperature
            }
        },
        timeout=300
    )

    response.raise_for_status()

    return response.json()["message"]


# Основная функция агента
def run_agent(question, model, max_steps, temperature):

    messages = [
        {
            "role": "system",
            "content": (
                "Ты помощник по психологии. "
                "Отвечай понятно и используй инструменты, "
                "если они нужны для ответа. "
                "Не выдумывай результаты работы инструментов."
            )
        },
        {
            "role": "user",
            "content": question
        }
    ]

    # Здесь будут храниться все шаги работы агента
    steps = []

    for step_number in range(1, max_steps + 1):

        # Получаем ответ модели
        message = call_model(
            messages,
            TOOLS,
            model,
            temperature
        )

        tool_calls = message.get("tool_calls", [])
        assistant_content = message.get("content", "")

        # Если модель не вызвала инструменты, это финальный ответ
        if not tool_calls:

            steps.append({
                "step": step_number,
                "tool_calls": [],
                "assistant_content": assistant_content
            })

            return {
                "answer": assistant_content,
                "steps": steps
            }

        # Сохраняем сообщение модели с вызовами инструментов
        messages.append(message)

        # Информация о вызовах на текущем шаге
        current_tool_calls = []

        for tool_call in tool_calls:

            function = tool_call.get("function", {})
            name = function.get("name", "")
            args = function.get("arguments", {})

            # Проверяем аргументы
            valid_args, error = validate_tool_args(name, args)

            if error is not None:

                result = (
                    f"Ошибка аргументов: {error}. "
                    "Попробуй вызвать инструмент снова "
                    "с корректными аргументами"
                )

            else:

                # Запускаем нужный инструмент
                try:
                    if name == "add_numbers":
                        result = add_numbers(**valid_args)

                    elif name == "lookup_glossary":
                        result = lookup_glossary(**valid_args)

                    else:
                        result = f"Инструмент {name} не существует."

                except Exception as error:
                    result = f"Ошибка выполнения инструмента: {error}"

            # Сохраняем вызов, аргументы и результат для интерфейса
            current_tool_calls.append({
                "name": name,
                "args": args,
                "result": str(result)
            })

            # Передаём результат обратно модели
            messages.append({
                "role": "tool",
                "tool_name": name,
                "content": str(result)
            })

        # Сохраняем весь текущий шаг
        steps.append({
            "step": step_number,
            "tool_calls": current_tool_calls,
            "assistant_content": assistant_content
        })

    # Если закончились шаги, просим модель дать итоговый ответ
    final_message = call_model(
        messages,
        [],
        model,
        temperature
    )

    answer = final_message.get("content", "")

    return {
        "answer": answer,
        "steps": steps
    }
