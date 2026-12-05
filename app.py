
import json
import logging
import re
import subprocess
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

from multi_agent_core import run_pipeline


# ==========================================
# 1. НАСТРОЙКИ И ПУТИ
# ==========================================

BASE_DIR = Path(__file__).parent

OLLAMA_URL = "http://localhost:11434"
DEFAULT_MODEL = "qwen2.5:3b"

GLOSSARY_PATH = BASE_DIR / "glossary.json"
NOTES_DIR = BASE_DIR / "notes"
LOG_PATH = BASE_DIR / "agent.log"
TEST_PATH = BASE_DIR / "test_questions.json"

st.set_page_config(
    page_title="Психологический AI-помощник",
    page_icon="🧠",
    layout="wide"
)


# ==========================================
# 2. СОЗДАНИЕ НЕОБХОДИМЫХ ФАЙЛОВ
# ==========================================

NOTES_DIR.mkdir(exist_ok=True)

if not GLOSSARY_PATH.exists():
    GLOSSARY_PATH.write_text("{}", encoding="utf-8")

if not LOG_PATH.exists():
    LOG_PATH.touch()

if not TEST_PATH.exists():
    example_questions = [
        {
            "question": "Что такое катастрофизация?",
            "expected_keywords_optional": ["самое худшее"]
        },
        {
            "question": "Что такое сверхобобщение?",
            "expected_keywords_optional": ["негативное событие"]
        },
        {
            "question": "Что такое персонализация?",
            "expected_keywords_optional": ["ответственность"]
        },
        {
            "question": "Что такое тревожность?",
            "expected_keywords_optional": ["опасность"]
        },
        {
            "question": "Что такое память?",
            "expected_keywords_optional": ["запоминание"]
        }
    ]

    TEST_PATH.write_text(
        json.dumps(
            example_questions,
            ensure_ascii=False,
            indent=4
        ),
        encoding="utf-8"
    )


# ==========================================
# 3. ЛОГИРОВАНИЕ
# ==========================================

logging.basicConfig(
    filename=str(LOG_PATH),
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    encoding="utf-8",
    force=True
)


def write_log(message):
    """Записывает сообщение в журнал."""
    logging.info(message)


def write_pipeline_logs(question, result):
    """Записывает результаты работы агентов."""

    write_log(f"Вопрос пользователя: {question}")
    write_log(f"Агент-ответчик: {result.get('answer', '')}")
    write_log(f"Агент-критик: {result.get('critique', '')}")
    write_log(f"Агент-корректор: {result.get('final_answer', '')}")

    if result.get("judge"):
        write_log(f"Агент-судья: {result['judge']}")


# ==========================================
# 4. РАБОТА С OLLAMA
# ==========================================

def get_models():
    """Получает список установленных моделей."""

    try:
        response = requests.get(
            f"{OLLAMA_URL}/api/tags",
            timeout=5
        )

        response.raise_for_status()

        return response.json().get("models", [])

    except requests.RequestException:
        return []


def check_ollama():
    """Проверяет подключение к Ollama."""

    try:
        response = requests.get(
            f"{OLLAMA_URL}/api/tags",
            timeout=5
        )

        return response.status_code == 200

    except requests.RequestException:
        return False


def run_ollama_command(arguments):
    """Выполняет команды управления моделями."""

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

        return False, result.stderr or result.stdout

    except subprocess.TimeoutExpired:
        return False, "Команда выполнялась слишком долго."

    except FileNotFoundError:
        return False, "Команда ollama не найдена."

    except Exception as error:
        return False, str(error)


def format_size(size):
    """Переводит размер модели в удобный формат."""

    size = int(size or 0)

    if size >= 1024 ** 3:
        return f"{size / (1024 ** 3):.2f} ГБ"

    return f"{size / (1024 ** 2):.1f} МБ"


# ==========================================
# 5. РАБОТА С ГЛОССАРИЕМ
# ==========================================

def load_glossary():
    """Загружает психологический словарь."""

    try:
        with open(
            GLOSSARY_PATH,
            "r",
            encoding="utf-8"
        ) as file:

            data = json.load(file)

        if isinstance(data, dict):
            return {
                str(key): str(value)
                for key, value in data.items()
            }

        if isinstance(data, list):
            result = {}

            for item in data:
                if isinstance(item, dict):
                    term = item.get(
                        "term",
                        item.get("название", "")
                    )

                    definition = item.get(
                        "definition",
                        item.get("определение", "")
                    )

                    if term:
                        result[str(term)] = str(definition)

            return result

        return {}

    except (OSError, json.JSONDecodeError):
        return {}


def save_glossary(data):
    """Сохраняет изменения в глоссарии."""

    with open(
        GLOSSARY_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=4
        )


def find_duplicates(terms):
    """Находит повторяющиеся названия терминов."""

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


# ==========================================
# 6. РАБОТА С ЗАМЕТКАМИ
# ==========================================

def valid_note_name(filename):
    """Проверяет правильность имени файла."""

    return bool(
        re.fullmatch(
            r"[A-Za-z0-9_]+\.txt",
            filename.strip()
        )
    )


# ==========================================
# 7. БОКОВАЯ ПАНЕЛЬ
# ==========================================

st.sidebar.title("🧠 Панель управления")

ollama_available = check_ollama()

if ollama_available:
    st.sidebar.success("Ollama подключена")
else:
    st.sidebar.error(
        "Ollama недоступна. Чат временно не работает."
    )

models_data = get_models()

models = [
    item["name"]
    for item in models_data
]

if models:
    default_index = (
        models.index(DEFAULT_MODEL)
        if DEFAULT_MODEL in models
        else 0
    )

    selected_model = st.sidebar.selectbox(
        "Выберите модель",
        models,
        index=default_index
    )

else:
    selected_model = DEFAULT_MODEL

    st.sidebar.warning(
        "Установленные модели не найдены."
    )

show_steps = st.sidebar.checkbox(
    "Показывать шаги ответчика",
    value=True
)

use_judge = st.sidebar.checkbox(
    "Вызывать судью",
    value=True
)

if st.sidebar.button("🗑 Очистить историю чата"):
    st.session_state.chat_history = []
    st.session_state.pop("example_question", None)
    st.rerun()


# ==========================================
# 8. ЗАГОЛОВОК ПРИЛОЖЕНИЯ
# ==========================================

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

    .agent-card {
        padding: 15px;
        border-radius: 12px;
        border: 1px solid rgba(128, 128, 128, 0.3);
        min-height: 180px;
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

st.divider()


# ==========================================
# 9. ВКЛАДКИ
# ==========================================

(
    tab_chat,
    tab_eval,
    tab_glossary,
    tab_notes,
    tab_models,
    tab_logs
) = st.tabs([
    "💬 Чат",
    "📊 Оценка",
    "📖 Глоссарий",
    "📝 Заметки",
    "🧠 Модели",
    "📜 Логи"
])


# ==========================================
# 10. ВКЛАДКА ЧАТА
# ==========================================

with tab_chat:

    st.header("Общение с помощником")

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # Отображение предыдущих сообщений
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Приветствие и примеры вопросов
    if not st.session_state.chat_history:

        st.subheader(
            "Здравствуйте! Я ваш психологический AI-помощник."
        )

        st.write(
            "Я могу объяснить психологические понятия, "
            "рассказать о психических процессах "
            "и помочь разобраться в когнитивных искажениях."
        )

        st.markdown("**Попробуйте задать один из вопросов:**")

        example_questions = [
            "Что такое катастрофизация?",
            "Объясни, что такое память.",
            "Что такое персонализация?",
            "Что такое тревожность?"
        ]

        example_cols = st.columns(4)

        for index, example in enumerate(example_questions):

            with example_cols[index]:

                if st.button(
                    example,
                    key=f"example_{index}",
                    use_container_width=True
                ):

                    st.session_state.example_question = example
                    st.rerun()

    if not ollama_available:
        st.error(
            "Для работы чата необходимо запустить Ollama. "
            "Остальные разделы приложения доступны."
        )

    # Поле для вопроса пользователя
    question = st.chat_input(
        "Введите свой вопрос...",
        disabled=not ollama_available
    )

    # Получение вопроса из кнопки-примера
    if not question:
        question = st.session_state.pop(
            "example_question",
            None
        )

    if question:

        st.session_state.chat_history.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):

            try:
                status = st.status(
                    "Агент-ответчик работает...",
                    expanded=True
                )

                def update_status(message):
                    status.update(
                        label=message,
                        state="running"
                    )

                result = run_pipeline(
                    question=question,
                    model=selected_model,
                    progress_callback=update_status,
                    use_judge=use_judge
                )

                status.update(
                    label="Все агенты завершили работу",
                    state="complete"
                )

                # Результаты трёх основных агентов
                col1, col2, col3 = st.columns(3)

                with col1:
                    st.subheader("1. Ответчик")
                    st.write(result["answer"])

                with col2:
                    st.subheader("2. Критик")
                    st.write(result["critique"])

                with col3:
                    st.subheader("3. Корректор")
                    st.write(result["final_answer"])

                # Проверка изменений корректора
                if (
                    result["final_answer"].strip()
                    == result["answer"].strip()
                ):
                    st.info(
                        "Корректор не изменил первоначальный ответ."
                    )
                else:
                    st.success(
                        "Корректор внёс изменения в ответ."
                    )

                # Результат судьи
                if result.get("judge"):

                    judge = result["judge"]

                    st.divider()
                    st.subheader("4. Оценка судьи")

                    score = judge["score"]
                    reason = judge["reason"]

                    if score > 0:
                        st.metric(
                            "Оценка ответа",
                            f"{score}/10"
                        )
                    else:
                        st.warning(
                            "Судье не удалось определить оценку."
                        )

                    st.write(reason)

                # Подробные шаги и вызовы инструментов
                if show_steps:

                    with st.expander(
                        "Подробные шаги работы агентов"
                    ):

                        for step in result["steps"]:

                            st.markdown(
                                f"**{step['name']}**"
                            )

                            st.write(step["content"])

                            if step.get("tool_calls"):

                                st.markdown(
                                    "**Вызовы инструментов:**"
                                )

                                for tool in step["tool_calls"]:

                                    st.write(
                                        f"Инструмент: {tool['name']}"
                                    )

                                    st.write(
                                        f"Аргументы: {tool['arguments']}"
                                    )

                                    st.write(
                                        f"Результат: {tool['result']}"
                                    )

                            st.divider()

                # Запись результатов в журнал
                write_pipeline_logs(question, result)

                # Сохранение итогового ответа в истории
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": result["final_answer"]
                })

            except Exception as error:

                st.error(
                    f"Ошибка при обработке вопроса: {error}"
                )

                write_log(
                    f"Ошибка чата: {error}"
                )


# ==========================================
# 11. ВКЛАДКА ОЦЕНКИ
# ==========================================

with tab_eval:

    st.header("Оценка работы агентов")

    st.write(
        "Проверьте работу системы на заранее подготовленных "
        "вопросах и сравните результаты четырёх агентов."
    )

    try:
        with open(
            TEST_PATH,
            "r",
            encoding="utf-8"
        ) as file:

            test_questions = json.load(file)

        if not isinstance(test_questions, list):
            test_questions = []

    except (OSError, json.JSONDecodeError):

        test_questions = []

        st.error(
            "Не удалось загрузить test_questions.json."
        )

    st.write(
        f"Количество тестовых вопросов: {len(test_questions)}"
    )

    valid_questions = [
        item for item in test_questions
        if isinstance(item, dict) and item.get("question")
    ]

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

            status_text.write(
                f"Выполняется тест {index + 1} из {total}"
            )

            try:
                result = run_pipeline(
                    question=test_question,
                    model=selected_model,
                    use_judge=use_judge
                )

                critique = result["critique"]

                critic_found = (
                    "проблем не найдено"
                    not in critique.casefold()
                )

                corrected = (
                    result["final_answer"].strip()
                    != result["answer"].strip()
                )

                judge = result.get("judge")

                if judge and judge["score"] > 0:
                    judge_score = judge["score"]
                else:
                    judge_score = "Нет оценки"

                evaluation_results.append({
                    "Вопрос": test_question,
                    "Ответчик": result["answer"],
                    "Критик нашёл": (
                        "Да" if critic_found else "Нет"
                    ),
                    "Корректор изменил": (
                        "Да" if corrected else "Нет"
                    ),
                    "Оценка судьи": judge_score
                })

                write_pipeline_logs(
                    test_question,
                    result
                )

            except Exception as error:

                evaluation_results.append({
                    "Вопрос": test_question,
                    "Ответчик": f"Ошибка: {error}",
                    "Критик нашёл": "—",
                    "Корректор изменил": "—",
                    "Оценка судьи": "—"
                })

                write_log(
                    f"Ошибка тестирования: {error}"
                )

            progress.progress(
                (index + 1) / total
            )

        status_text.write("Тестирование завершено.")

        st.session_state.evaluation_results = evaluation_results

    # Отображение результатов тестирования
    if "evaluation_results" in st.session_state:

        results = st.session_state.evaluation_results

        if results:

            st.subheader("Результаты тестирования")

            dataframe = pd.DataFrame(results)

            st.dataframe(
                dataframe,
                use_container_width=True,
                hide_index=True
            )

            valid_scores = [
                row["Оценка судьи"]
                for row in results
                if isinstance(
                    row["Оценка судьи"],
                    (int, float)
                )
            ]

            valid_critic_results = [
                row for row in results
                if row["Критик нашёл"] in ["Да", "Нет"]
            ]

            metric_col1, metric_col2 = st.columns(2)

            with metric_col1:

                if valid_scores:

                    average_score = (
                        sum(valid_scores) / len(valid_scores)
                    )

                    st.metric(
                        "Средняя оценка судьи",
                        f"{average_score:.1f}/10"
                    )

                else:
                    st.info(
                        "Нет оценок судьи для расчёта."
                    )

            with metric_col2:

                if valid_critic_results:

                    found_count = sum(
                        row["Критик нашёл"] == "Да"
                        for row in valid_critic_results
                    )

                    percentage = (
                        found_count / len(valid_critic_results)
                    ) * 100

                    st.metric(
                        "Доля случаев, где критик нашёл проблемы",
                        f"{percentage:.1f}%"
                    )

                else:
                    st.info(
                        "Нет результатов для расчёта."
                    )


# ==========================================
# 12. ВКЛАДКА ГЛОССАРИЯ
# ==========================================

with tab_glossary:

    st.header("Редактирование глоссария")

    glossary = load_glossary()

    glossary_rows = [
        {
            "Термин": term,
            "Определение": definition
        }
        for term, definition in glossary.items()
    ]

    edited_glossary = st.data_editor(
        pd.DataFrame(
            glossary_rows,
            columns=["Термин", "Определение"]
        ),
        column_config={
            "Термин": st.column_config.TextColumn(
                "Термин"
            ),
            "Определение": st.column_config.TextColumn(
                "Определение",
                width="large"
            )
        },
        num_rows="dynamic",
        use_container_width=True,
        hide_index=True
    )

    if st.button("💾 Сохранить глоссарий"):

        new_glossary = {}

        for _, row in edited_glossary.iterrows():

            term = str(row["Термин"]).strip()
            definition = str(row["Определение"]).strip()

            if term:
                new_glossary[term] = definition

        duplicates = find_duplicates(
            edited_glossary["Термин"].tolist()
        )

        if duplicates:

            st.warning(
                "Обнаружены повторяющиеся термины: "
                + ", ".join(duplicates)
            )

        else:

            save_glossary(new_glossary)

            st.success(
                "Глоссарий успешно сохранён."
            )

            st.rerun()

    if st.button("🔄 Перечитать глоссарий"):
        st.rerun()

    st.divider()

    st.subheader("Добавить новый термин")

    new_term = st.text_input(
        "Название термина",
        key="new_term"
    )

    new_definition = st.text_area(
        "Определение термина",
        key="new_definition"
    )

    if st.button("Добавить термин"):

        if not new_term.strip() or not new_definition.strip():

            st.warning(
                "Заполните оба поля."
            )

        else:

            current_glossary = load_glossary()

            exists = any(
                term.casefold() == new_term.strip().casefold()
                for term in current_glossary
            )

            if exists:

                st.warning(
                    "Такой термин уже есть в глоссарии."
                )

            else:

                current_glossary[new_term.strip()] = (
                    new_definition.strip()
                )

                save_glossary(current_glossary)

                st.success("Термин добавлен.")
                st.rerun()


# ==========================================
# 13. ВКЛАДКА ЗАМЕТОК
# ==========================================

with tab_notes:

    st.header("Заметки")

    note_files = sorted(
        NOTES_DIR.glob("*.txt")
    )

    if note_files:

        selected_note = st.selectbox(
            "Выберите заметку",
            note_files,
            format_func=lambda path: path.name
        )

        note_text = selected_note.read_text(
            encoding="utf-8"
        )

        edited_note = st.text_area(
            "Содержимое заметки",
            value=note_text,
            height=400,
            key=f"note_{selected_note.name}"
        )

        if st.button("💾 Сохранить заметку"):

            selected_note.write_text(
                edited_note,
                encoding="utf-8"
            )

            st.success("Заметка сохранена.")

    else:

        st.info("Пока нет заметок.")

    st.divider()

    st.subheader("Создать новую заметку")

    new_note_name = st.text_input(
        "Имя файла",
        placeholder="например, psychology.txt"
    )

    new_note_content = st.text_area(
        "Текст новой заметки",
        height=150
    )

    if st.button("Создать новую заметку"):

        if not valid_note_name(new_note_name):

            st.warning(
                "Используйте латинские буквы, цифры "
                "и подчёркивания. Имя должно заканчиваться на .txt."
            )

        else:

            new_note_path = NOTES_DIR / new_note_name

            if new_note_path.exists():

                st.warning(
                    "Файл с таким именем уже существует."
                )

            else:

                new_note_path.write_text(
                    new_note_content,
                    encoding="utf-8"
                )

                st.success("Заметка создана.")
                st.rerun()

    st.caption(
        "Заметки можно создавать, редактировать и сохранять. "
        "Агент-ответчик может читать их с помощью инструмента read_notes."
    )


# ==========================================
# 14. ВКЛАДКА МОДЕЛЕЙ
# ==========================================

with tab_models:

    st.header("Управление моделями Ollama")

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

        st.dataframe(
            models_table,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.warning(
            "Не удалось получить список моделей."
        )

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

                success, output = run_ollama_command([
                    "pull",
                    pull_name.strip()
                ])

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

    delete_model = st.selectbox(
        "Выберите модель для удаления",
        current_models,
        format_func=lambda item: item["name"],
        key="delete_model"
    ) if current_models else None

    confirm_delete = st.checkbox(
        "Я подтверждаю удаление выбранной модели."
    )

    if st.button(
        "🗑 Удалить модель",
        disabled=(
            not current_models
            or not confirm_delete
        )
    ):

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


# ==========================================
# 15. ВКЛАДКА ЛОГОВ
# ==========================================

with tab_logs:

    st.header("Журнал работы системы")

    if LOG_PATH.exists():

        try:
            log_lines = LOG_PATH.read_text(
                encoding="utf-8",
                errors="replace"
            ).splitlines()

            log_lines = log_lines[-500:]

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

            search_text = st.text_input(
                "Поиск по тексту"
            )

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

            st.write(
                f"Найдено строк: {len(filtered_lines)}"
            )

            if filtered_lines:

                st.code(
                    "\n".join(filtered_lines),
                    language="text",
                    line_numbers=True
                )

            else:

                st.info(
                    "По заданным условиям ничего не найдено."
                )

            st.divider()

            confirm_clear_logs = st.checkbox(
                "Подтверждаю очистку журнала."
            )

            if st.button(
                "Очистить лог",
                disabled=not confirm_clear_logs
            ):

                LOG_PATH.write_text(
                    "",
                    encoding="utf-8"
                )

                st.success("Лог очищен.")
                st.rerun()

        except OSError as error:

            st.error(
                f"Не удалось прочитать лог: {error}"
            )

    else:

        st.info(
            "Файл agent.log отсутствует."
        )

