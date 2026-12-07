import os
import json
import requests
import numpy as np
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DOCS_JSON = BASE_DIR / "documents.json" # Читаем новый JSON
OUT_CHUNKS = BASE_DIR / "chunks.json"
OUT_EMBEDDINGS = BASE_DIR / "embeddings.npy"

EMBED_URL = "http://localhost:11434/api/embed"
EMBED_MODEL = "nomic-embed-text:latest"

CHUNK_SIZE = 512
OVERLAP = 64
BATCH_SIZE = 2
FORCE_REBUILD = "--force" in sys.argv

def check_existing_index():
    if OUT_CHUNKS.exists() and OUT_EMBEDDINGS.exists():
        if not FORCE_REBUILD:
            print("Индекс уже построен. Если вы изменили документы, удалите chunks.json и embeddings.npy и запустите снова")
            return True
        print("Флаг --force обнаружен. Перестраиваем индекс заново.")
    return False

try:
    import tiktoken
    tokenizer = tiktoken.get_encoding("cl100k_base")
    USE_TIKTOKEN = True
    print("Используется токенизатор tiktoken.")
except ImportError:
    tokenizer = None
    USE_TIKTOKEN = False
    print("Внимание: tiktoken не установлен. Используется подсчёт по словам.")

def count_tokens(text):
    if USE_TIKTOKEN:
        return len(tokenizer.encode(text))
    return len(text.split())

def split_into_chunks(text):
    chunks = []
    if USE_TIKTOKEN:
        tokens = tokenizer.encode(text)
        start = 0
        while start < len(tokens):
            end = min(start + CHUNK_SIZE, len(tokens))
            chunk = tokenizer.decode(tokens[start:end])
            if chunk.strip(): chunks.append(chunk)
            if end == len(tokens): break
            start = end - OVERLAP
    else:
        words = text.split()
        start = 0
        while start < len(words):
            end = min(start + CHUNK_SIZE, len(words))
            chunk = " ".join(words[start:end])
            if chunk.strip(): chunks.append(chunk)
            if end == len(words): break
            start = end - OVERLAP
    return chunks

def get_embeddings_batch(texts):
    if not texts: return []
    payload = {"model": EMBED_MODEL, "input": texts}
    response = requests.post(EMBED_URL, json=payload, timeout=600)
    if response.status_code != 200:
        raise RuntimeError(f"Ошибка Ollama: HTTP {response.status_code}\n{response.text}")
    data = response.json()
    if "embeddings" not in data:
        raise RuntimeError(f"В ответе Ollama отсутствуют embeddings: {data}")
    return data["embeddings"]

def build_and_save_index():
    print("=" * 60)
    print("ПОСТРОЕНИЕ RAG-ИНДЕКСА")
    print("=" * 60)

    if not DOCS_JSON.exists():
        raise FileNotFoundError(f"Не найден {DOCS_JSON}. Запустите parse_pdf.py")
    
    with open(DOCS_JSON, "r", encoding="utf-8-sig") as f:
        docs = json.load(f)
    
    print(f"\nДокументов прочитано: {len(docs)}")

    all_chunks = [] # Теперь это список словарей {"source": ..., "text": ...}
    
    for doc in docs:
        source = doc.get("source", "unknown")
        text = doc.get("text", "")
        if not text.strip(): continue
        
        doc_chunks = split_into_chunks(text)
        for ch in doc_chunks:
            all_chunks.append({"source": source, "text": ch})
        print(f"  {source}: {len(doc_chunks)} чанков")

    if not all_chunks:
        raise RuntimeError("Текст пустой — нечего индексировать.")

    print(f"\nПолучено чанков: {len(all_chunks)}")
    print("Считаю эмбеддинги...")

    all_vectors = []
    texts = [c["text"] for c in all_chunks] # Передаём только текст

    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i:i + BATCH_SIZE]
        print(f"Батч {i // BATCH_SIZE + 1}: чанки {i + 1}–{i + len(batch)}...")
        try:
            vectors = get_embeddings_batch(batch)
            all_vectors.extend(vectors)
        except requests.exceptions.ConnectionError:
            raise RuntimeError("Ollama не запущена.")

    if len(all_vectors) != len(all_chunks):
        raise RuntimeError("Количество эмбеддингов не совпадает с количеством чанков.")

    arr = np.array(all_vectors, dtype=np.float32)
    print(f"\nРазмерность эмбеддингов: {arr.shape}")

    with open(OUT_CHUNKS, "w", encoding="utf-8") as file:
        json.dump(all_chunks, file, ensure_ascii=False, indent=2)

    np.save(OUT_EMBEDDINGS, arr)

    print("\n" + "=" * 60)
    print("ИНДЕКСАЦИЯ УСПЕШНО ЗАВЕРШЕНА!")
    print("=" * 60)

if __name__ == "__main__":
    try:
        if check_existing_index(): sys.exit(0)
        build_and_save_index()
    except Exception as error:
        print("\nОШИБКА ПРИ ПОСТРОЕНИИ ИНДЕКСА:")
        print(error)