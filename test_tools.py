from tools import add_numbers, lookup_glossary, read_notes


def test_add_numbers_positive():
    assert add_numbers(2, 3) == 5
    assert add_numbers(10, 5) == 15


def test_add_numbers_negative_and_zero():
    assert add_numbers(-2, 2) == 0
    assert add_numbers(-4, -3) == -7
    assert add_numbers(0, 0) == 0


def test_lookup_glossary_existing_term():
    result = lookup_glossary("рабочая память")
    assert "информацию" in result.casefold()


def test_lookup_glossary_missing_term():
    result = lookup_glossary("несуществующий термин")
    assert "не найден" in result.casefold()


def test_lookup_glossary_empty_term():
    result = lookup_glossary("")
    assert "не найден" in result.casefold()


def test_read_notes_existing_file():
    result = read_notes("basic_psychology.txt")
    assert result
    assert "не найден" not in result.casefold()


def test_read_notes_missing_file():
    result = read_notes("несуществующий_файл.txt")
    assert "не найден" in result.casefold()


def test_read_notes_blocks_parent_directory_path():
    # Передача пути с ../ не должна позволять читать файлы вне папки notes.
    result = read_notes("../glossary.json")
    assert "не найден" in result.casefold()


if __name__ == "__main__":
    tests_to_run = [
        test_add_numbers_positive,
        test_add_numbers_negative_and_zero,
        test_lookup_glossary_existing_term,
        test_lookup_glossary_missing_term,
        test_lookup_glossary_empty_term,
        test_read_notes_existing_file,
        test_read_notes_missing_file,
        test_read_notes_blocks_parent_directory_path,
    ]

    for test in tests_to_run:
        test()
        print(f"Пройдено: {test.__name__}")

    print(f"\nВсе проверки пройдены: {len(tests_to_run)}")
