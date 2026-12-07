import json
import re
from pathlib import Path

import numpy as np
import requests
from rank_bm25 import BM25Okapi


# ============================================================
# НАСТРОЙКИ
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

CHAT_URL = "http://localhost:11434/api/chat"
EMBED_URL = "http://localhost:11434/api/embed"
TAGS_URL = "http://localhost:11434/api/tags"

EMBED_MODEL = "nomic-embed-text:latest"

SEARCH_TOP_K = 10
RRF_K = 60
MIN_SIMILARITY = 0.20
MIN_BM25_SCORE = 0.0
REQUEST_TIMEOUT = 120


# ============================================================
# ПОЛУЧЕНИЕ СПИСКА МОДЕЛЕЙ OLLAMA
# ============================================================

def get_ollama_models():
    """Возвращает список моделей, установленных в Ollama."""
    response = requests.get(TAGS_URL, timeout=10)
    response.raise_for_status()
    data = response.json()
    return data.get("models", [])


# ============================================================
# ЗАГРУЗКА ГОТОВОГО RAG-ИНДЕКСА
# ============================================================

def load_index():
    """Загружает chunks.json и embeddings.npy и проверяет совместимость."""
    chunks_path = BASE_DIR / "chunks.json"
    embeddings_path = BASE_DIR / "embeddings.npy"

    if not chunks_path.exists():
        raise FileNotFoundError(
            f"Не найден файл с фрагментами: {chunks_path}"
        )

    if not embeddings_path.exists():
        raise FileNotFoundError(
            f"Не найден файл эмбеддингов: {embeddings_path}"
        )

    with open(chunks_path, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    embeddings = np.load(embeddings_path)

    if not isinstance(chunks, list):
        raise RuntimeError("Файл chunks.json должен содержать список.")

    if not chunks:
        raise RuntimeError("Файл chunks.json не содержит фрагментов.")

    if embeddings.ndim != 2:
        raise RuntimeError(
            "Файл embeddings.npy должен содержать двумерный массив."
        )

    if len(chunks) != embeddings.shape[0]:
        raise RuntimeError(
            "Количество чанков не совпадает с количеством эмбеддингов: "
            f"{len(chunks)} и {embeddings.shape[0]}."
        )

    chunks = [
        item if isinstance(item, str) else json.dumps(
            item, ensure_ascii=False
        )
        for item in chunks
    ]

    # Убираем пустые фрагменты вместе с соответствующими им векторами,
    # сохраняя совпадение индексов чанков и эмбеддингов.
    valid_indices = [
        index for index, chunk in enumerate(chunks)
        if chunk.strip()
    ]

    if not valid_indices:
        raise RuntimeError("В chunks.json нет непустых текстовых фрагментов.")

    if len(valid_indices) != len(chunks):
        chunks = [chunks[index] for index in valid_indices]
        embeddings = embeddings[valid_indices]

    return chunks, embeddings


# ============================================================
# ПОДГОТОВКА ТЕКСТА И BM25
# ============================================================

def tokenize(text):
    """Разбивает русский и английский текст на слова."""
    return re.findall(r"[a-zа-яё0-9]+", str(text).casefold())


def build_bm25_index(chunks):
    """Создаёт индекс BM25 для поиска по словам."""
    tokenized_chunks = [tokenize(chunk) for chunk in chunks]

    if not tokenized_chunks or not any(tokenized_chunks):
        raise RuntimeError(
            "Невозможно создать BM25: в chunks.json нет текста."
        )

    return BM25Okapi(tokenized_chunks)


# ============================================================
# ЭМБЕДДИНГ ВОПРОСА
# ============================================================

def get_embedding(text):
    """Получает вектор текста через локальную Ollama."""
    payload = {
        "model": EMBED_MODEL,
        "input": text,
    }

    response = requests.post(
        EMBED_URL,
        json=payload,
        timeout=REQUEST_TIMEOUT,
    )
    response.raise_for_status()

    data = response.json()

    if "embeddings" in data and data["embeddings"]:
        vector = data["embeddings"][0]
    elif "embedding" in data:
        vector = data["embedding"]
    else:
        raise RuntimeError(
            "Ollama не вернула эмбеддинг. "
            f"Ответ сервера: {str(data)[:500]}"
        )

    vector = np.asarray(vector, dtype=np.float32)

    if vector.ndim != 1 or vector.size == 0:
        raise RuntimeError("Ollama вернула эмбеддинг неверного формата.")

    return vector


# ============================================================
# КОСИНУСНОЕ СХОДСТВО
# ============================================================

def cosine_similarity(a, b):
    """Вычисляет косинусное сходство двух векторов."""
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)

    if a.shape != b.shape:
        raise ValueError(
            f"Размеры векторов не совпадают: {a.shape} и {b.shape}"
        )

    denominator = np.linalg.norm(a) * np.linalg.norm(b)

    if denominator == 0:
        return 0.0

    return float(np.dot(a, b) / denominator)


# ============================================================
# ВЕКТОРНЫЙ ПОИСК
# ============================================================

def vector_search(question, embeddings):
    """Возвращает пары (сходство, индекс_чанка)."""
    question_embedding = get_embedding(question)
    embeddings_array = np.asarray(embeddings, dtype=np.float32)

    if embeddings_array.ndim != 2:
        raise RuntimeError("Эмбеддинги должны быть двумерным массивом.")

    if embeddings_array.shape[0] == 0:
        return []

    if question_embedding.shape[0] != embeddings_array.shape[1]:
        raise RuntimeError(
            "Размер эмбеддинга вопроса не совпадает с индексом. "
            f"Вопрос: {question_embedding.shape[0]}, "
            f"индекс: {embeddings_array.shape[1]}. "
            "Возможно, индекс создан другой embedding-моделью."
        )

    vector_norms = np.linalg.norm(embeddings_array, axis=1)
    query_norm = np.linalg.norm(question_embedding)

    if query_norm == 0:
        raise RuntimeError("Эмбеддинг вопроса состоит из нулей.")

    denominators = vector_norms * query_norm
    denominators[denominators == 0] = 1e-12

    scores = np.dot(
        embeddings_array,
        question_embedding,
    ) / denominators

    ranked = [
        (float(score), int(index))
        for index, score in enumerate(scores)
    ]

    ranked.sort(key=lambda item: item[0], reverse=True)
    return ranked[:SEARCH_TOP_K]


# ============================================================
# ПОИСК BM25
# ============================================================

def bm25_search(question, bm25_index):
    """Возвращает пары (оценка_BM25, индекс_чанка)."""
    query_tokens = tokenize(question)

    if not query_tokens:
        return []

    scores = bm25_index.get_scores(query_tokens)

    results = [
        (float(score), int(index))
        for index, score in enumerate(scores)
    ]

    results.sort(key=lambda item: item[0], reverse=True)
    return results[:SEARCH_TOP_K]


# ============================================================
# ОБЪЕДИНЕНИЕ РЕЗУЛЬТАТОВ RRF
# ============================================================

def reciprocal_rank_fusion(vector_results, bm25_results):
    """
    Объединяет результаты формата (оценка, индекс_чанка)
    методом Reciprocal Rank Fusion.
    """
    rrf_scores = {}

    for rank, (_, chunk_id) in enumerate(vector_results, start=1):
        rrf_scores[int(chunk_id)] = (
            rrf_scores.get(int(chunk_id), 0.0)
            + 1.0 / (RRF_K + rank)
        )

    for rank, (_, chunk_id) in enumerate(bm25_results, start=1):
        rrf_scores[int(chunk_id)] = (
            rrf_scores.get(int(chunk_id), 0.0)
            + 1.0 / (RRF_K + rank)
        )

    return sorted(
        rrf_scores.items(),
        key=lambda item: item[1],
        reverse=True,
    )


# ============================================================
# РАСШИРЕНИЕ ПОИСКОВЫХ ЗАПРОСОВ
# ============================================================

TRANSLATIONS = {
    "рабочая память": "working memory",
    "долговременная память": "long-term memory",
    "кратковременная память": "short-term memory",
    "сенсорная память": "sensory memory",
    "избирательное внимание": "selective attention",
    "внимание": "attention",
    "восприятие": "perception",
    "ощущение": "sensation",
    "мышление": "thinking",
    "воображение": "imagination",
    "речь": "speech",
}

WORKING_MEMORY_TERMS = (
    "working memory",
    "baddeley",
    "baddeley and hitch",
    "phonological loop",
    "visuospatial sketchpad",
    "visuospatial sketch pad",
    "central executive",
    "episodic buffer",
)


def make_search_queries(question):
    """
    Создаёт основной запрос и дополнительные формулировки для BM25.
    Векторный поиск выполняется только по исходному вопросу.
    """
    question_lower = str(question).casefold()
    queries = [str(question)]

    for russian, english in TRANSLATIONS.items():
        if russian in question_lower:
            queries.append(english)

    is_working_memory_query = any(
        term in question_lower
        for term in (
            "рабочая память",
            "рабочей памяти",
            "working memory",
            "бэддели",
            "бэддел",
            "baddeley",
            "хитч",
            "hitch",
        )
    )

    if is_working_memory_query:
        queries.extend([
            "Baddeley and Hitch working memory model",
            "phonological loop visuospatial sketchpad central executive",
            "episodic buffer working memory",
        ])

    unique_queries = []
    seen = set()

    for query in queries:
        normalized = query.casefold().strip()
        if normalized and normalized not in seen:
            seen.add(normalized)
            unique_queries.append(query)

    return unique_queries, is_working_memory_query


# ============================================================
# ГИБРИДНЫЙ ПОИСК
# ============================================================

def find_relevant_chunks(
    question,
    chunks,
    embeddings,
    bm25_index,
    top_k=3,
):
    """
    Гибридный поиск.
    Возвращает список:
    [(текст_чанка, индекс_чанка, сходство), ...]
    """
    if not question or not str(question).strip():
        return []

    if not chunks:
        return []

    queries, is_working_memory_query = make_search_queries(question)

    # Один запрос к Ollama для векторного поиска.
    vector_results = vector_search(question, embeddings)

    # Собираем лучшие BM25-оценки для каждого индекса чанка.
    # bm25_search возвращает (score, chunk_id), а здесь словарь
    # хранит chunk_id в ключе и score в значении.
    combined_bm25_scores = {}

    for query in queries:
        for score, chunk_id in bm25_search(query, bm25_index):
            chunk_id = int(chunk_id)
            combined_bm25_scores[chunk_id] = max(
                combined_bm25_scores.get(chunk_id, float("-inf")),
                float(score),
            )

    # ВАЖНО: items() здесь возвращает (chunk_id, bm25_score).
    bm25_results = sorted(
        combined_bm25_scores.items(),
        key=lambda item: item[1],
        reverse=True,
    )[:SEARCH_TOP_K]

    fused_scores = {}
    similarity_by_id = {}
    bm25_by_id = {}

    for rank, (similarity, chunk_id) in enumerate(
        vector_results,
        start=1,
    ):
        chunk_id = int(chunk_id)
        fused_scores[chunk_id] = (
            fused_scores.get(chunk_id, 0.0)
            + 1.0 / (RRF_K + rank)
        )
        similarity_by_id[chunk_id] = float(similarity)

    # ИСПРАВЛЕНО: правильный порядок — chunk_id, bm25_score.
    for rank, (chunk_id, bm25_score) in enumerate(
        bm25_results,
        start=1,
    ):
        chunk_id = int(chunk_id)
        bm25_score = float(bm25_score)

        fused_scores[chunk_id] = (
            fused_scores.get(chunk_id, 0.0)
            + 1.0 / (RRF_K + rank)
        )
        bm25_by_id[chunk_id] = bm25_score

    # Повышаем приоритет фрагментов с точными названиями компонентов
    # только для вопросов о рабочей памяти.
    if is_working_memory_query:
        for chunk_id in list(fused_scores):
            if not isinstance(chunk_id, (int, np.integer)):
                continue
            if not 0 <= int(chunk_id) < len(chunks):
                continue

            chunk_text = chunks[int(chunk_id)].casefold()

            if "working memory" in chunk_text:
                fused_scores[chunk_id] += 0.04

            if "baddeley and hitch" in chunk_text:
                fused_scores[chunk_id] += 0.18
            elif "baddeley" in chunk_text:
                fused_scores[chunk_id] += 0.12

            if "phonological loop" in chunk_text:
                fused_scores[chunk_id] += 0.07

            if (
                "visuospatial sketchpad" in chunk_text
                or "visuospatial sketch pad" in chunk_text
            ):
                fused_scores[chunk_id] += 0.07

            if "central executive" in chunk_text:
                fused_scores[chunk_id] += 0.07

            if "episodic buffer" in chunk_text:
                fused_scores[chunk_id] += 0.07

    ranked_chunks = sorted(
        fused_scores.items(),
        key=lambda item: item[1],
        reverse=True,
    )

    results = []
    requested_top_k = max(1, int(top_k))

    for chunk_id, fused_score in ranked_chunks:
        if not isinstance(chunk_id, (int, np.integer)):
            continue

        chunk_id = int(chunk_id)

        if not 0 <= chunk_id < len(chunks):
            continue

        similarity = similarity_by_id.get(chunk_id, 0.0)
        bm25_score = bm25_by_id.get(chunk_id, 0.0)
        chunk_text = chunks[chunk_id].casefold()

        has_exact_topic_term = (
            is_working_memory_query
            and any(term in chunk_text for term in WORKING_MEMORY_TERMS)
        )

        is_relevant = (
            similarity >= MIN_SIMILARITY
            or bm25_score > MIN_BM25_SCORE
            or has_exact_topic_term
        )

        if is_relevant:
            results.append((
                chunks[chunk_id],
                chunk_id,
                similarity,
            ))

        if len(results) >= requested_top_k:
            break

    return results


# ============================================================
# СОЗДАНИЕ ПРОМПТА ДЛЯ RAG
# ============================================================

def build_prompt(question, relevant_chunks):
    """Формирует сообщения для чат-модели на основе найденных фрагментов."""
    context_parts = []

    for chunk, chunk_id, similarity in relevant_chunks:
        context_parts.append(
            f"[Фрагмент {chunk_id + 1}]\n{chunk}"
        )

    context = "\n\n".join(context_parts)

    if not context:
        context = "Подходящие фрагменты в учебных материалах не найдены."

    system_text = (
        "Ты — помощник по психологии. "
        "Отвечай на русском языке. "
        "Используй предоставленные фрагменты как основной источник, "
        "если они действительно относятся к вопросу. "
        "Не приписывай источникам сведения, которых в них нет. "
        "Если информации недостаточно, прямо скажи об этом. "
        "Не заменяй специальные психологические термины похожими словами. "
        "Если вопрос касается конкретной теории или модели, "
        "сохраняй точные названия её компонентов. "
        "Отвечай понятно, последовательно и без лишних повторов."
    )

    user_text = (
        f"Найденные фрагменты учебных материалов:\n{context}\n\n"
        f"Вопрос пользователя: {question}\n\n"
        "Сначала проверь, действительно ли фрагменты относятся к вопросу. "
        "Если относятся, дай ответ по ним. "
        "Если не относятся или не содержат нужной информации, "
        "не выдумывай ответ и сообщи об ограничении."
    )

    return [
        {"role": "system", "content": system_text},
        {"role": "user", "content": user_text},
    ]


# ============================================================
# ПОТОКОВАЯ ГЕНЕРАЦИЯ ОТВЕТА OLLAMA
# ============================================================

def ask_model_stream(messages, model, temperature=0.2):
    """Постепенно получает ответ от Ollama."""
    payload = {
        "model": model,
        "messages": messages,
        "stream": True,
        "options": {
            "temperature": temperature,
            "num_predict": 250,
            "repeat_penalty": 1.15,
            "repeat_last_n": 64,
        },
    }

    with requests.post(
        CHAT_URL,
        json=payload,
        stream=True,
        timeout=(30, 1800),
    ) as response:
        response.raise_for_status()

        for line in response.iter_lines(decode_unicode=True):
            if not line:
                continue

            if isinstance(line, bytes):
                line = line.decode("utf-8")

            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue

            message = data.get("message", {})
            part = message.get("content", "")

            if part:
                yield part

            if data.get("done", False):
                break


# ============================================================
# ОБЫЧНЫЙ ВАРИАНТ ДЛЯ СОВМЕСТИМОСТИ
# ============================================================

def ask_model(messages, model, temperature=0.2):
    """Собирает полный ответ из потоковых частей."""
    return "".join(
        ask_model_stream(messages, model, temperature)
    )
