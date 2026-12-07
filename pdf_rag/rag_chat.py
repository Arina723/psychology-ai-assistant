import json
import requests
import numpy as np
from rank_bm25 import BM25Okapi

CHAT_URL = "http://localhost:11434/api/chat"
EMBED_URL = "http://localhost:11434/api/embed"

CHAT_MODEL = "tinydolphin:latest"
EMBED_MODEL = "nomic-embed-text"

TOP_K = 3
SEARCH_TOP_K = 10
RRF_K = 60
MIN_SIMILARITY = 0.35
MIN_BM25_SCORE = 4.0
TEMPERATURE = 0.3

def load_data():
    with open("chunks.json", "r", encoding="utf-8") as f:
        chunks = json.load(f) # Теперь это список словарей {"source":..., "text":...}
    embeddings = np.load("embeddings.npy")
    if len(chunks) != embeddings.shape[0]:
        raise RuntimeError("Количество чанков не совпадает с количеством эмбеддингов.")
    return chunks, embeddings

def build_bm25(chunks):
    # Извлекаем именно текст для BM25
    tokenized_chunks = [chunk["text"].lower().split() for chunk in chunks]
    return BM25Okapi(tokenized_chunks)

def get_embedding(text):
    payload = {"model": EMBED_MODEL, "input": text}
    response = requests.post(EMBED_URL, json=payload, timeout=120)
    response.raise_for_status()
    data = response.json()
    if "embeddings" not in data or not data["embeddings"]:
        raise RuntimeError("Ollama не вернула эмбеддинг.")
    return data["embeddings"][0]

def cosine_similarity(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    return 0.0 if denominator == 0 else float(np.dot(a, b) / denominator)

def vector_search(question, embeddings):
    q_emb = get_embedding(question)
    scores = [(cosine_similarity(q_emb, v), i) for i, v in enumerate(embeddings)]
    scores.sort(key=lambda item: item[0], reverse=True)
    return scores[:SEARCH_TOP_K]

def bm25_search(question, bm25_index):
    scores = bm25_index.get_scores(question.lower().split())
    results = [(float(score), i) for i, score in enumerate(scores)]
    results.sort(key=lambda item: item[0], reverse=True)
    return results[:SEARCH_TOP_K]

def reciprocal_rank_fusion(vector_results, bm25_results):
    rrf_scores = {}
    for rank, (score, chunk_id) in enumerate(vector_results, start=1):
        rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0) + 1 / (RRF_K + rank)
    for rank, (score, chunk_id) in enumerate(bm25_results, start=1):
        rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0) + 1 / (RRF_K + rank)
    return sorted(rrf_scores.items(), key=lambda item: item[1], reverse=True)

def find_relevant_chunks(question, chunks, embeddings, bm25_index):
    vector_results = vector_search(question, embeddings)
    bm25_results = bm25_search(question, bm25_index)
    
    max_bm25 = max((score for score, _ in bm25_results), default=0)
    if max_bm25 < MIN_BM25_SCORE:
        print("\nВопрос недостаточно связан с содержанием документов.")
        return []

    fused = reciprocal_rank_fusion(vector_results, bm25_results)
    sim_by_id = {chunk_id: score for score, chunk_id in vector_results}
    
    relevant = []
    for chunk_id, rrf_score in fused:
        if sim_by_id.get(chunk_id, 0) >= MIN_SIMILARITY:
            relevant.append(chunks[chunk_id]) # Возвращаем словарь {"source":..., "text":...}
    
    relevant = relevant[:TOP_K]
    print(f"\nНайдено подходящих фрагментов: {len(relevant)}")
    for i, ch in enumerate(relevant, 1):
        print(f"  [{i}] Источник: {ch['source']}")
    
    return relevant

def build_prompt(question, relevant_chunks):
    context_parts = []
    for i, ch in enumerate(relevant_chunks, start=1):
        # Добавляем источник в контекст
        context_parts.append(f"[Фрагмент {i} | Источник: {ch['source']}]\n{ch['text']}")
    context = "\n\n".join(context_parts)

    system_text = (
        "Ты — помощник по психологии. Отвечай только на основании предоставленных фрагментов. "
        "Не используй знания из интернета. Не придумывай факты. "
        "Если ответа нет, напиши: «В предоставленных материалах ответа нет». "
        "Отвечай на русском языке. Обязательно указывай, из какого источника взята информация (например: 'Согласно book.pdf...')."
    )
    return [
        {"role": "system", "content": system_text},
        {"role": "user", "content": f"Фрагменты:\n{context}\n\nВопрос: {question}"}
    ]

def ask_model(messages):
    payload = {
        "model": CHAT_MODEL, "messages": messages, "stream": True,
        "options": {"temperature": TEMPERATURE, "num_predict": 250, "repeat_penalty": 1.2, "repeat_last_n": 64}
    }
    response = requests.post(CHAT_URL, json=payload, stream=True, timeout=(30, 600))
    if response.status_code == 404:
        raise RuntimeError(f"Модель {CHAT_MODEL} не найдена в Ollama.")
    response.raise_for_status()
    answer = ""
    for line in response.iter_lines():
        if not line: continue
        data = json.loads(line.decode("utf-8"))
        if "message" in data:
            part = data["message"].get("content", "")
            print(part, end="", flush=True)
            answer += part
        if data.get("done", False): break
    print()
    return answer

def main():
    try:
        chunks, embeddings = load_data()
        bm25_index = build_bm25(chunks)
    except Exception as e:
        print(f"Ошибка загрузки данных: {e}")
        return

    print("\nRAG-ассистент запущен.")
    print(f"Модель: {CHAT_MODEL}, фрагментов: {len(chunks)}")
    print("Введите вопрос или 'выход'.\n")

    while True:
        question = input("Вы: ").strip()
        if question.lower() in ("выход", "exit", "quit"):
            print("До свидания!"); break
        if not question: continue

        print("\nПоиск информации...")
        try:
            relevant = find_relevant_chunks(question, chunks, embeddings, bm25_index)
        except Exception as e:
            print(f"Ошибка поиска: {e}"); continue

        if not relevant:
            print("\nВ предоставленных материалах ответа нет.\n"); continue

        print("\nОтвет:\n")
        try:
            ask_model(build_prompt(question, relevant))
        except Exception as e:
            print(f"\nОшибка генерации: {e}")
        print()

if __name__ == "__main__":
    main()