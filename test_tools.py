
from tools import add_numbers, lookup_glossary, read_notes


# 1. Проверка калькулятора
def test_add_numbers():
    assert add_numbers(2, 3) == 5
    assert add_numbers(-2, 2) == 0
    print("Калькулятор работает правильно.")


# 2. Проверка глоссария
def test_lookup_glossary():
    # Проверяем существующий термин
    result = lookup_glossary("память")
    assert "запоминания" in result.lower()

    # Проверяем несуществующий термин
    result = lookup_glossary("несуществующий термин")
    assert "не найден" in result.lower()

    # Проверяем пустой запрос
    result = lookup_glossary("")
    assert "не найден" in result.lower()

    print("Проверка глоссария пройдена.")


# 3. Проверка заметок
def test_read_notes():
    # Проверяем существующую заметку
    result = read_notes("basic_psychology.txt")
    assert "Психология" in result

    # Проверяем отсутствующую заметку
    result = read_notes("missing_file.txt")
    assert "не найдена" in result.lower()

    print("Проверка заметок пройдена.")


# Запуск всех проверок
if __name__ == "__main__":
    test_add_numbers()
    test_lookup_glossary()
    test_read_notes()

    print("\nВсе проверки завершены!")

