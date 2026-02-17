"""
Скрипт для запуска интерактивного поиска.
"""
import sys
from pathlib import Path

# Добавляем src в путь для импорта
sys.path.insert(0, str(Path(__file__).parent / "src"))

try:
    from src.searcher import create_searcher
except ImportError:
    print("Ошибка: Не удалось импортировать модули из src.")
    print("Убедитесь, что вы находитесь в корневой директории проекта.")
    sys.exit(1)


def main():
    """Запуск интерактивного поиска."""
    print("=== Local RAG Indexer - Интерактивный поиск ===")
    print("Загрузка индекса...")
    
    # Создаём поисковик
    searcher = create_searcher()
    
    if searcher is None:
        print("Ошибка: Не удалось загрузить индекс. Убедитесь, что индекс создан.")
        print("Запустите: python main.py")
        sys.exit(1)
    
    # Показываем статистику
    stats = searcher.get_index_stats()
    print(f"\nИндекс загружен успешно!")
    print(f"  Всего векторов: {stats.get('total_vectors', 'N/A')}")
    print(f"  Размерность: {stats.get('embedding_dimension', 'N/A')}")
    print(f"  Записей метаданных: {stats.get('metadata_count', 'N/A')}")
    
    # Интерактивный цикл
    print("\nВведите запрос для поиска (или 'quit' для выхода):")
    
    while True:
        try:
            query = input("\nЗапрос: ").strip()
            
            if query.lower() in ['quit', 'exit', 'q']:
                print("Выход...")
                break
                
            if not query:
                print("Пожалуйста, введите запрос")
                continue
            
            print(f"\nПоиск: '{query}'")
            print("-" * 60)
            
            # Выполняем поиск
            results = searcher.search(query, k=5)
            
            # Выводим результаты
            searcher.print_results(results)
            
            if not results:
                print("\nРезультаты не найдены. Попробуйте другой запрос.")
            
        except KeyboardInterrupt:
            print("\n\nВыход...")
            break
        except Exception as e:
            print(f"\nОшибка: {e}")
            continue


if __name__ == "__main__":
    main()