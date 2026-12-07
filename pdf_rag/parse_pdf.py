from pathlib import Path
from pypdf import PdfReader
import json

BASE_DIR = Path(__file__).resolve().parent

PDF_FILES = [
    "book.pdf",
    "cogfoundations.pdf",
    "Psychology2e_WEB.pdf"
]

OUTPUT_TXT = BASE_DIR / "documents.txt"
OUTPUT_JSON = BASE_DIR / "documents.json" # НОВОЕ: для правильного RAG

def clean_text(text):
    text = text.replace("\x00", "")
    lines = [line.strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line).strip()

def main():
    all_documents_txt = []
    structured_docs = [] # НОВОЕ: список словарей {source, text}

    for pdf_name in PDF_FILES:
        pdf_path = BASE_DIR / pdf_name

        if not pdf_path.exists():
            print(f"Файл не найден: {pdf_name}")
            continue

        print(f"\nОбрабатывается: {pdf_name}")

        try:
            reader = PdfReader(str(pdf_path))

            if reader.is_encrypted:
                print(f"PDF защищён паролем: {pdf_name}")
                continue

            pages_text = []

            for page_number, page in enumerate(reader.pages, start=1):
                try:
                    page_text = page.extract_text()
                    if page_text and page_text.strip():
                        pages_text.append(clean_text(page_text))
                    else:
                        print(f"Пустая страница: {page_number}")
                except Exception as error:
                    print(f"Ошибка на странице {page_number}: {error}")

            full_text = "\n\n".join(pages_text)

            # Добавляем в текстовый файл (с маркером)
            all_documents_txt.append(
                f"\n\n{'=' * 60}\n"
                f"ИСТОЧНИК: {pdf_name}\n"
                f"{'=' * 60}\n\n"
                f"{full_text}"
            )

            # Добавляем в структурированный список (без маркеров, чисто текст)
            structured_docs.append({
                "source": pdf_name,
                "text": full_text
            })

            print(f"Страниц: {len(reader.pages)}")
            print(f"Извлечено символов: {len(full_text)}")

        except Exception as error:
            print(f"Ошибка обработки {pdf_name}: {error}")

    if not all_documents_txt:
        print("Не удалось извлечь текст ни из одного PDF.")
        return

    # Сохраняем TXT (как было)
    combined_text = "\n\n".join(all_documents_txt)
    OUTPUT_TXT.write_text(combined_text, encoding="utf-8")

    # Сохраняем JSON (НОВОЕ)
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(structured_docs, f, ensure_ascii=False, indent=2)

    print("\nОбработка завершена!")
    print(f"Всего источников: {len(all_documents_txt)}")
    print(f"Всего символов: {len(combined_text)}")
    print(f"Результат сохранён в: {OUTPUT_TXT} и {OUTPUT_JSON}")

if __name__ == "__main__":
    main()
