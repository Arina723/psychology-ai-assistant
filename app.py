import json
import logging
import os
import re
import subprocess
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

from multi_agent_core import run_pipeline


# =========================================================
# 1. НАСТРОЙКИ И ПУТИ
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

# URL Ollama берём из переменной окружения (для локального запуска — localhost).
# На Streamlit Cloud переменная не задана, поэтому используется localhost,
# который в облаке недоступен — приложение автоматически уходит в демо-режим.
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
DEFAULT_MODEL = "qwen2.5:7b"

GLOSSARY_PATH = BASE_DIR / "glossary.json"
NOTES_DIR = BASE_DIR / "notes"
LOG_PATH = BASE_DIR / "agent.log"
CHAT_HISTORY_PATH = BASE_DIR / "chat_history.json"
TEST_PATH = BASE_DIR / "test_questions.json"

st.set_page_config(
    page_title="Психологический AI-помощник",
    page_icon="🧠",
    layout="wide"
)

# --- Безопасная инициализация файлов (на Streamlit Cloud ФС read-only) ---
try:
    NOTES_DIR.mkdir(exist_ok=True)
    if not GLOSSARY_PATH.exists():
        GLOSSARY_PATH.write_text("{}", encoding="utf-8")
    if not LOG_PATH.exists():
        LOG_PATH.touch()
    if not TEST_PATH.exists():
        default_questions = [
            {"question": "Что такое ощущение?"},
            {"question": "Чем восприятие отличается от ощущения?"},
            {"question": "Что такое внимание?"},
            {"question": "Что такое рабочая память?"},
            {"question": "Какие виды долговременной памяти существуют?"},
            {"question": "Что такое сенсорная память?"},
            {"question": "Чем кратковременная память отличается от долговременной?"}
        ]
        TEST_PATH.write_text(
            json.dumps(default_questions, ensure_ascii=False, indent=4),
            encoding="utf-8"
        )
except OSError:
    # Файловая система доступна только для чтения (Streamlit Cloud) —
    # это нормально для демо-версии, просто пропускаем инициализацию.
    pass


# =========================================================
# 2. ЛОГИРОВАНИЕ И ИСТОРИЯ
# =========================================================

try:
    logging.basicConfig(
        filename=str(LOG_PATH),
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        encoding="utf-8",
        force=True
    )
except OSError:
    # Если лог-файл недоступен для записи — логируем только в память.
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        force=True
    )


def write_log(message):
    try:
        logging.info(str(message))
    except OSError:
        pass


def write_pipeline_logs(question, result):
    write_log(f"Вопрос пользователя: {question}")
    write_log(f"Агент-ответчик: {result.get('answer', '')}")
    write_log(f"Агент-критик: {result.get('critique', '')}")
    write_log(f"Агент-корректор: {result.get('final_answer', '')}")
    if result.get("judge") is not None:
        write_log(f"Агент-судья: {result['judge']}")


def load_chat_history():
    """Восстанавливает историю чата после перезапуска Streamlit."""
    try:
        data = json.loads(CHAT_HISTORY_PATH.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return [
                item for item in data
                if isinstance(item, dict)
                and item.get("role") in ("user", "assistant")
                and isinstance(item.get("content"), str)
            ]
    except (OSError, json.JSONDecodeError):
        pass
    return []


def save_chat_history(history):
    """Безопасно сохраняет историю чата на диск (на облаке — молча пропускает)."""
    try:
        temporary_path = CHAT_HISTORY_PATH.with_suffix(".tmp")
        temporary_path.write_text(
            json.dumps(history, ensure_ascii=False, indent=2),
            encoding="utf-8"
        )
        temporary_path.replace(CHAT_HISTORY_PATH)
    except OSError:
        # На Streamlit Cloud запись запрещена — история живёт только в session_state.
        pass


def format_judge(judge):
    """Преобразует результат судьи в читаемый текст."""
    if isinstance(judge, dict):
        score = judge.get("score", "Не указана")
        reason = judge.get("reason", "Причина оценки не указана.")
        return f"**Оценка:** {score}/10\n\n**Обоснование:** {reason}"
    if judge is None:
        return "Судья не вызывался."
    return str(judge)


# =========================================================
# 3. РАБОТА С OLLAMA
# =========================================================

def get_models():
    try:
        response = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
        response.raise_for_status()
        return response.json().get("models", [])
    except requests.RequestException:
        return []


def check_ollama():
    try:
        response = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
        return response.status_code == 200
    except requests.RequestException:
        return False


def run_ollama_command(arguments):
    try:
        result = subprocess.run(
            ["ollama"] + arguments,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=1800
        )
        if result.returncode == 0:
            return True, result.stdout or "Команда выполнена."
        return False, result.stderr or result.stdout or "Команда завершилась с ошибкой."
    except subprocess.TimeoutExpired:
        return False, "Команда выполнялась слишком долго."
    except FileNotFoundError:
        return False, (
            "Команда ollama не найдена. Проверьте установку Ollama "
            "и доступность программы в PATH."
        )
    except Exception as error:
        return False, str(error)


def format_size(size):
    size = int(size or 0)
    if size >= 1024 ** 3:
        return f"{size / (1024 ** 3):.2f} ГБ"
    return f"{size / (1024 ** 2):.1f} МБ"


# =========================================================
# 4. РАБОТА С ГЛОССАРИЕМ
# =========================================================

def load_glossary():
    try:
        data = json.loads(GLOSSARY_PATH.read_text(encoding="utf-8"))

        if isinstance(data, dict):
            return {str(key): str(value) for key, value in data.items()}

        if isinstance(data, list):
            result = {}
            for item in data:
                if not isinstance(item, dict):
                    continue
                term = item.get("term", item.get("название", ""))
                definition = item.get("definition", item.get("определение", ""))
                if term:
                    result[str(term)] = str(definition)
            return result

        return {}
    except (OSError, json.JSONDecodeError):
        return {}


def save_glossary(data):
    try:
        GLOSSARY_PATH.write_text(
            json.dumps(data, ensure_ascii=False, indent=4),
            encoding="utf-8"
        )
        return True
    except OSError:
        return False


def find_duplicates(terms):
    normalized = [
        str(term).strip().casefold()
        for term in terms
        if str(term).strip()
    ]
    seen = set()
    duplicates = set()
    for term in normalized:
        if term in seen:
            duplicates.add(term)
        seen.add(term)
    return duplicates


# =========================================================
# 5. РАБОТА С ЗАМЕТКАМИ
# =========================================================

def valid_note_name(filename):
    filename = filename.strip()
    return bool(re.fullmatch(r"[\w-]+\.txt", filename, flags=re.UNICODE))


# =========================================================
# 6. БОКОВАЯ ПАНЕЛЬ
# =========================================================

st.sidebar.title("🧠 Панель управления")

ollama_available = check_ollama()

# Демо-режим включается, когда Ollama недоступна (например, на Streamlit Cloud).
IS_CLOUD_DEMO = not ollama_available

if ollama_available:
    st.sidebar.success("Ollama подключена")
else:
    st.sidebar.warning(
        "Ollama недоступна — включён демонстрационный режим. "
        "Полноценная работа с агентами возможна только при локальном запуске."
    )

models_data = get_models()
models = [item.get("name", "") for item in models_data if item.get("name")]

if models:
    default_index = models.index(DEFAULT_MODEL) if DEFAULT_MODEL in models else 0
    selected_model = st.sidebar.selectbox(
        "Выберите модель",
        models,
        index=default_index
    )
else:
    selected_model = DEFAULT_MODEL
    st.sidebar.info("Установленные модели не найдены (демо-режим).")

show_steps = st.sidebar.checkbox("Показывать подробные шаги", value=True)
use_judge = st.sidebar.checkbox("Вызывать судью", value=True)

if st.sidebar.button("🗑 Очистить историю чата"):
    st.session_state.chat_history = []
    st.session_state.pop("example_question", None)
    save_chat_history([])
    st.rerun()


# =========================================================
# 7. ЗАГОЛОВОК ПРИЛОЖЕНИЯ
# =========================================================

st.markdown(
    """
    <style>
    .main-title {
        font-size: 34px;
        font-weight: 700;
        background: linear-gradient(90deg, #7666d8, #42a5a5);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    </style>
    """,
    unsafe_allow_html=True
)

st.markdown(
    '<div class="main-title">🧠 Психологический AI-помощник</div>',
    unsafe_allow_html=True
)

st.write(
    "Мультиагентная система, в которой несколько AI-агентов "
    "последовательно формируют, проверяют и улучшают ответ."
)
st.info(
    "Ассистент не заменяет консультацию специалиста. "
    "Ответы носят информационный характер."
)

# Баннер демо-режима для облачной версии
if IS_CLOUD_DEMO:
    st.warning(
        "🌐 **Демонстрационный режим.** Приложение развёрнуто на Streamlit "
        "Community Cloud, где недоступна локальная модель Ollama. "
        "Интерфейс и структура проекта доступны для просмотра, но агенты "
        "не могут генерировать ответы. Полноценная работа — при локальном "
        "запуске (см. README)."
    )

st.divider()


# =========================================================
# 8. СОЗДАНИЕ ВКЛАДОК
# =========================================================

tab_chat, tab_eval, tab_glossary, tab_notes, tab_models, tab_logs = st.tabs(
    ["💬 Чат", "📊 Оценка", "📖 Глоссарий", "📝 Заметки", "🧠 Модели", "📜 Логи"]
)


# =========================================================
# 9. ВКЛАДКА ЧАТА
# =========================================================

with tab_chat:
    st.header("Общение с помощником")

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = load_chat_history()

    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if not st.session_state.chat_history:
        st.subheader("Здравствуйте! Я ваш психологический AI-помощник.")
        st.write(
            "Я могу объяснять психологические понятия, рассказывать "
            "о психических процессах и помогать разбираться в темах "
            "когнитивной психологии."
        )
        st.markdown("**Попробуйте задать один из вопросов:**")
        example_questions = [
            "Что такое ощущение?",
            "Объясни, что такое память.",
            "Что такое внимание?",
            "Что такое рабочая память?"
        ]
        example_cols = st.columns(4)
        for index, example in enumerate(example_questions):
            with example_cols[index]:
                if st.button(example, key=f"example_{index}", use_container_width=True):
                    st.session_state.example_question = example
                    st.rerun()

    if not ollama_available:
        st.info(
            "В демонстрационном режиме чат недоступен: для генерации ответов "
            "нужна запущенная Ollama. Остальные вкладки можно просмотреть."
        )

    question = st.chat_input(
        "Введите свой вопрос...",
        disabled=not ollama_available
    )

    if not question:
        question = st.session_state.pop("example_question", None)

    if question:
        st.session_state.chat_history.append({
            "role": "user",
            "content": question
        })
        assistant_index = len(st.session_state.chat_history)
        st.session_state.chat_history.append({
            "role": "assistant",
            "content": "_Запрос принят. Агент-ответчик начинает работу..._"
        })
        save_chat_history(st.session_state.chat_history)

        with st.chat_message("assistant"):
            status = st.status("Агент-ответчик работает...", expanded=True)
            assistant_placeholder = st.empty()

            def update_status(message):
                status.update(label=message, state="running")

            def save_agent_stage(stage, payload):
                """Обновляет сообщение ассистента после каждого этапа pipeline."""
                history = st.session_state.chat_history
                if assistant_index >= len(history):
                    return

                previous = history[assistant_index].get("content", "")

                if stage == "started":
                    content = (
                        f"**Вопрос:** {question}\n\n"
                        "_Агенты начали обработку вопроса._"
                    )
                elif stage == "answer":
                    content = (
                        f"**Вопрос:** {question}\n\n"
                        f"**Ответчик:**\n\n{payload.get('answer', '')}"
                    )
                elif stage == "critique":
                    content = (
                        previous
                        + f"\n\n**Критик:**\n\n{payload.get('critique', '')}"
                    )
                elif stage == "correction":
                    content = (
                        previous
                        + f"\n\n**Итоговый ответ:**\n\n"
                        + f"{payload.get('final_answer', '')}"
                    )
                    if payload.get("note"):
                        content += f"\n\n_Примечание: {payload['note']}_"
                elif stage == "judge":
                    content = (
                        previous
                        + "\n\n**Судья:**\n\n"
                        + format_judge(payload.get("judge"))
                    )
                elif stage == "complete":
                    content = (
                        f"**Вопрос:** {question}\n\n"
                        f"**Ответчик:**\n\n{payload.get('answer', '')}\n\n"
                        f"**Критик:**\n\n{payload.get('critique', '')}\n\n"
                        f"**Итоговый ответ:**\n\n"
                        f"{payload.get('final_answer', '')}"
                    )
                    if payload.get("judge") is not None:
                        content += (
                            "\n\n**Судья:**\n\n"
                            + format_judge(payload.get("judge"))
                        )
                elif stage == "error":
                    content = (
                        previous
                        + f"\n\n**Ошибка:** {payload.get('message', '')}"
                    )
                else:
                    content = previous

                history[assistant_index]["content"] = content
                save_chat_history(history)

                assistant_placeholder.markdown(content)
                write_log(f"Промежуточный этап сохранён: {stage}")

            try:
                result = run_pipeline(
                    question=question,
                    model=selected_model,
                    progress_callback=update_status,
                    use_judge=use_judge,
                    stage_callback=save_agent_stage
                )

                status.update(
                    label="Все агенты завершили работу",
                    state="complete"
                )

                col1, col2, col3 = st.columns(3)
                with col1:
                    st.subheader("1. Ответчик")
                    st.write(result.get("answer", "Ответ отсутствует."))
                with col2:
                    st.subheader("2. Критик")
                    st.write(result.get("critique", "Проверка отсутствует."))
                with col3:
                    st.subheader("3. Корректор")
                    st.write(result.get("final_answer", "Итоговый ответ отсутствует."))

                if (
                    str(result.get("final_answer", "")).strip()
                    == str(result.get("answer", "")).strip()
                ):
                    st.info("Корректор не изменил первоначальный ответ.")
                else:
                    st.success("Корректор внёс изменения в ответ.")

                judge = result.get("judge")
                if isinstance(judge, dict):
                    st.divider()
                    st.subheader("4. Оценка судьи")
                    score = judge.get("score", 0)
                    if isinstance(score, (int, float)) and score > 0:
                        st.metric("Оценка ответа", f"{score}/10")
                    else:
                        st.warning("Судье не удалось определить оценку.")
                    st.write(judge.get("reason", "Причина оценки не указана."))

                if show_steps:
                    with st.expander("Подробные шаги работы агентов"):
                        for step in result.get("steps", []):
                            if not isinstance(step, dict):
                                st.write(step)
                                continue

                            st.markdown(f"**{step.get('name', 'Агент')}**")
                            st.write(step.get("content", ""))

                            tool_calls = step.get("tool_calls", [])
                            if isinstance(tool_calls, list) and tool_calls:
                                st.markdown("**Вызовы инструментов:**")
                                for tool in tool_calls:
                                    if not isinstance(tool, dict):
                                        st.write(tool)
                                        continue
                                    st.write(
                                        f"Инструмент: "
                                        f"{tool.get('name', 'Неизвестный инструмент')}"
                                    )
                                    if tool.get("arguments") is not None:
                                        st.write(
                                            f"Входные данные: {tool.get('arguments')}"
                                        )
                                    if tool.get("result") is not None:
                                        st.write(f"Результат: {tool.get('result')}")
                            st.divider()

                write_pipeline_logs(question, result)

            except Exception as error:
                status.update(label="Обработка прервана", state="error")
                error_text = f"Обработка не завершена: {error}"
                st.error(error_text)

                current_content = st.session_state.chat_history[assistant_index]["content"]
                st.session_state.chat_history[assistant_index]["content"] = (
                    current_content + f"\n\n**{error_text}**"
                )
                assistant_placeholder.markdown(
                    st.session_state.chat_history[assistant_index]["content"]
                )
                save_chat_history(st.session_state.chat_history)
                write_log(f"Ошибка чата: {error}")


# =========================================================
# 10. ВКЛАДКА ОЦЕНКИ
# =========================================================

with tab_eval:
    st.header("Оценка работы агентов")

    if IS_CLOUD_DEMO:
        st.info(
            "📊 В демонстрационном режиме тестирование недоступно: "
            "для прогона вопросов нужна запущенная Ollama. "
            "Полная версия с оценкой работает при локальном запуске (см. README)."
        )
    else:
        st.write(
            "Проверьте работу системы на заранее подготовленных вопросах "
            "и сравните результаты четырёх агентов."
        )

        try:
            test_questions = json.loads(TEST_PATH.read_text(encoding="utf-8"))
            if not isinstance(test_questions, list):
                test_questions = []
        except (OSError, json.JSONDecodeError):
            test_questions = []
            st.error("Не удалось загрузить test_questions.json.")

        valid_questions = [
            item for item in test_questions
            if isinstance(item, dict) and item.get("question")
        ]

        st.write(f"Количество тестовых вопросов: {len(valid_questions)}")

        if st.button(
            "▶ Прогнать все тесты",
            disabled=not ollama_available or not valid_questions
        ):
            evaluation_results = []
            progress = st.progress(0)
            status_text = st.empty()
            total = len(valid_questions)

            for index, item in enumerate(valid_questions):
                test_question = item["question"]
                status_text.write(f"Выполняется тест {index + 1} из {total}")

                try:
                    result = run_pipeline(
                        question=test_question,
                        model=selected_model,
                        use_judge=use_judge
                    )

                    critique = str(result.get("critique", ""))
                    critic_found = "проблем не найдено" not in critique.casefold()
                    corrected = (
                        str(result.get("final_answer", "")).strip()
                        != str(result.get("answer", "")).strip()
                    )

                    judge = result.get("judge")
                    judge_score = (
                        judge.get("score", "Нет оценки")
                        if isinstance(judge, dict)
                        else "Нет оценки"
                    )

                    evaluation_results.append({
                        "Вопрос": test_question,
                        "Ответчик": result.get("answer", ""),
                        "Критик нашёл": "Да" if critic_found else "Нет",
                        "Корректор изменил": "Да" if corrected else "Нет",
                        "Оценка судьи": judge_score
                    })

                    write_pipeline_logs(test_question, result)

                except Exception as error:
                    evaluation_results.append({
                        "Вопрос": test_question,
                        "Ответчик": f"Ошибка: {error}",
                        "Критик нашёл": "—",
                        "Корректор изменил": "—",
                        "Оценка судьи": "—"
                    })
                    write_log(f"Ошибка тестирования: {error}")

                progress.progress((index + 1) / total)

            status_text.write("Тестирование завершено.")
            st.session_state.evaluation_results = evaluation_results

        if "evaluation_results" in st.session_state:
            results = st.session_state.evaluation_results

            if results:
                st.subheader("Результаты тестирования")
                st.dataframe(
                    pd.DataFrame(results),
                    use_container_width=True,
                    hide_index=True
                )

                valid_scores = [
                    row["Оценка судьи"]
                    for row in results
                    if isinstance(row["Оценка судьи"], (int, float))
                    and row["Оценка судьи"] > 0
                ]

                valid_critic_results = [
                    row for row in results
                    if row["Критик нашёл"] in ["Да", "Нет"]
                ]

                metric_col1, metric_col2 = st.columns(2)

                with metric_col1:
                    if valid_scores:
                        average_score = sum(valid_scores) / len(valid_scores)
                        st.metric("Средняя оценка судьи", f"{average_score:.1f}/10")
                    else:
                        st.info("Нет оценок судьи для расчёта.")

                with metric_col2:
                    if valid_critic_results:
                        found_count = sum(
                            row["Критик нашёл"] == "Да"
                            for row in valid_critic_results
                        )
                        percentage = found_count / len(valid_critic_results) * 100
                        st.metric(
                            "Доля случаев, где критик нашёл проблемы",
                            f"{percentage:.1f}%"
                        )
                    else:
                        st.info("Нет результатов для расчёта.")


# =========================================================
# 11. ВКЛАДКА ГЛОССАРИЯ
# =========================================================

with tab_glossary:
    st.header("Глоссарий психологических терминов")
    glossary = load_glossary()

    if IS_CLOUD_DEMO:
        st.info(
            "📖 В демонстрационном режиме глоссарий доступен только для "
            "просмотра. Редактирование работает при локальном запуске."
        )

    glossary_rows = [
        {"Термин": term, "Определение": definition}
        for term, definition in glossary.items()
    ]

    edited_glossary = st.data_editor(
        pd.DataFrame(glossary_rows, columns=["Термин", "Определение"]),
        column_config={
            "Термин": st.column_config.TextColumn("Термин"),
            "Определение": st.column_config.TextColumn(
                "Определение",
                width="large"
            )
        },
        num_rows="dynamic" if not IS_CLOUD_DEMO else "fixed",
        use_container_width=True,
        hide_index=True,
        disabled=IS_CLOUD_DEMO,
    )

    if not IS_CLOUD_DEMO:
        if st.button("💾 Сохранить глоссарий"):
            new_glossary = {}
            for _, row in edited_glossary.iterrows():
                term = str(row["Термин"]).strip()
                definition = str(row["Определение"]).strip()
                if term:
                    new_glossary[term] = definition

            duplicates = find_duplicates(edited_glossary["Термин"].tolist())

            if duplicates:
                st.warning(
                    "Обнаружены повторяющиеся термины: "
                    + ", ".join(sorted(duplicates))
                )
            elif save_glossary(new_glossary):
                st.success("Глоссарий успешно сохранён.")
                st.rerun()
            else:
                st.error("Не удалось сохранить глоссарий (файловая система недоступна).")

        if st.button("🔄 Перечитать глоссарий"):
            st.rerun()

        st.divider()
        st.subheader("Добавить новый термин")

        new_term = st.text_input("Название термина", key="new_term")
        new_definition = st.text_area("Определение термина", key="new_definition")

        if st.button("Добавить термин"):
            if not new_term.strip() or not new_definition.strip():
                st.warning("Заполните оба поля.")
            else:
                current_glossary = load_glossary()
                exists = any(
                    term.casefold() == new_term.strip().casefold()
                    for term in current_glossary
                )

                if exists:
                    st.warning("Такой термин уже есть в глоссарии.")
                else:
                    current_glossary[new_term.strip()] = new_definition.strip()
                    if save_glossary(current_glossary):
                        st.success("Термин добавлен.")
                        st.rerun()
                    else:
                        st.error("Не удалось сохранить термин.")


# =========================================================
# 12. ВКЛАДКА ЗАМЕТОК
# =========================================================

with tab_notes:
    st.header("Заметки")

    if IS_CLOUD_DEMO:
        st.info(
            "📝 В демонстрационном режиме заметки доступны только для "
            "просмотра. Создание и редактирование работают при локальном запуске."
        )

    note_files = sorted(NOTES_DIR.glob("*.txt"))

    if note_files:
        selected_note = st.selectbox(
            "Выберите заметку",
            note_files,
            format_func=lambda path: path.name
        )

        try:
            note_text = selected_note.read_text(encoding="utf-8")
        except OSError as error:
            note_text = f"Не удалось прочитать заметку: {error}"

        edited_note = st.text_area(
            "Содержимое заметки",
            value=note_text,
            height=400,
            key=f"note_{selected_note.name}",
            disabled=IS_CLOUD_DEMO,
        )

        if not IS_CLOUD_DEMO:
            if st.button("💾 Сохранить заметку"):
                try:
                    selected_note.write_text(edited_note, encoding="utf-8")
                    st.success("Заметка сохранена.")
                except OSError as error:
                    st.error(f"Не удалось сохранить заметку: {error}")
    else:
        st.info("Пока нет заметок.")

    if not IS_CLOUD_DEMO:
        st.divider()
        st.subheader("Создать новую заметку")

        new_note_name = st.text_input(
            "Имя файла",
            placeholder="например, psychology.txt"
        )
        new_note_content = st.text_area("Текст новой заметки", height=150)

        if st.button("Создать новую заметку"):
            if not valid_note_name(new_note_name):
                st.warning(
                    "Используйте буквы, цифры, дефис или подчёркивание. "
                    "Имя должно заканчиваться на .txt."
                )
            else:
                new_note_path = NOTES_DIR / new_note_name.strip()
                if new_note_path.exists():
                    st.warning("Файл с таким именем уже существует.")
                else:
                    try:
                        new_note_path.write_text(new_note_content, encoding="utf-8")
                        st.success("Заметка создана.")
                        st.rerun()
                    except OSError as error:
                        st.error(f"Не удалось создать заметку: {error}")

    st.caption(
        "Заметки можно создавать, редактировать и сохранять. "
        "Агент-ответчик может читать их с помощью инструмента read_notes."
    )


# =========================================================
# 13. ВКЛАДКА МОДЕЛЕЙ
# =========================================================

with tab_models:
    st.header("Управление моделями Ollama")

    if IS_CLOUD_DEMO:
        st.info(
            "🧠 В демонстрационном режиме управление моделями недоступно: "
            "на Streamlit Cloud нет локальной Ollama. "
            "Полная версия работает при локальном запуске (см. README)."
        )
    else:
        current_models = get_models()

        if current_models:
            models_table = pd.DataFrame([
                {
                    "Название": model.get("name", ""),
                    "Размер": format_size(model.get("size", 0)),
                    "Изменена": model.get("modified_at", "")
                }
                for model in current_models
            ])
            st.dataframe(models_table, use_container_width=True, hide_index=True)
        else:
            st.warning("Не удалось получить список моделей.")

        st.divider()
        st.subheader("Загрузить модель")
        pull_name = st.text_input(
            "Название модели для загрузки",
            placeholder="например, qwen2.5:3b"
        )

        if st.button("⬇ Скачать модель"):
            if not pull_name.strip():
                st.warning("Введите название модели.")
            else:
                with st.spinner("Загрузка модели..."):
                    success, output = run_ollama_command(["pull", pull_name.strip()])
                if success:
                    st.success("Модель загружена.")
                    st.code(output)
                    st.rerun()
                else:
                    st.error("Не удалось загрузить модель.")
                    st.code(output)

        st.divider()
        st.subheader("Создать псевдоним модели")

        source_model = st.text_input(
            "Полное название модели",
            placeholder="например, qwen2.5:3b"
        )
        alias_model = st.text_input(
            "Название псевдонима",
            placeholder="например, my-psychology-model"
        )

        if st.button("Создать псевдоним"):
            if not source_model.strip() or not alias_model.strip():
                st.warning("Заполните оба поля.")
            else:
                with st.spinner("Создание псевдонима..."):
                    success, output = run_ollama_command([
                        "cp",
                        source_model.strip(),
                        alias_model.strip()
                    ])
                if success:
                    st.success("Псевдоним создан.")
                    st.code(output)
                    st.rerun()
                else:
                    st.error("Не удалось создать псевдоним.")
                    st.code(output)

        st.divider()
        st.subheader("Удалить модель")

        if current_models:
            delete_model = st.selectbox(
                "Выберите модель для удаления",
                current_models,
                format_func=lambda item: item.get("name", ""),
                key="delete_model"
            )
            confirm_delete = st.checkbox("Я подтверждаю удаление выбранной модели.")

            if st.button("🗑 Удалить модель", disabled=not confirm_delete):
                with st.spinner("Удаление модели..."):
                    success, output = run_ollama_command([
                        "rm",
                        delete_model["name"]
                    ])
                if success:
                    st.success("Модель удалена.")
                    st.code(output)
                    st.rerun()
                else:
                    st.error("Не удалось удалить модель.")
                    st.code(output)
        else:
            st.info("Нет моделей для удаления.")


# =========================================================
# 14. ВКЛАДКА ЛОГОВ
# =========================================================

with tab_logs:
    st.header("Журнал работы системы")

    if IS_CLOUD_DEMO:
        st.info(
            "📜 В демонстрационном режиме журнал недоступен: "
            "на Streamlit Cloud файловая система только для чтения. "
            "Полная версия с логами работает при локальном запуске."
        )
    else:
        if LOG_PATH.exists():
            try:
                log_lines = LOG_PATH.read_text(
                    encoding="utf-8",
                    errors="replace"
                ).splitlines()[-500:]

                role_filter = st.selectbox(
                    "Фильтр по роли",
                    [
                        "Все",
                        "Агент-ответчик",
                        "Агент-критик",
                        "Агент-корректор",
                        "Агент-судья"
                    ]
                )
                search_text = st.text_input("Поиск по тексту")

                filtered_lines = []
                for line in log_lines:
                    if (
                        role_filter != "Все"
                        and role_filter.casefold() not in line.casefold()
                    ):
                        continue
                    if search_text.casefold() not in line.casefold():
                        continue
                    filtered_lines.append(line)

                st.write(f"Найдено строк: {len(filtered_lines)}")

                if filtered_lines:
                    st.code(
                        "\n".join(filtered_lines),
                        language="text",
                        line_numbers=True
                    )
                else:
                    st.info("По заданным условиям ничего не найдено.")

                st.divider()
                confirm_clear_logs = st.checkbox("Подтверждаю очистку журнала.")

                if st.button("Очистить лог", disabled=not confirm_clear_logs):
                    try:
                        LOG_PATH.write_text("", encoding="utf-8")
                        st.success("Лог очищен.")
                        st.rerun()
                    except OSError as error:
                        st.error(f"Не удалось очистить лог: {error}")

            except OSError as error:
                st.error(f"Не удалось прочитать лог: {error}")
        else:
            st.info("Файл agent.log отсутствует.")
