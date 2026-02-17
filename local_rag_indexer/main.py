"""
Главный модуль для индексации документов.
Точка входа в RAG Pipeline.
"""

import sys
import argparse
import logging
from pathlib import Path

# Добавляем src в путь для импорта
sys.path.insert(0, str(Path(__file__).parent / "src"))

from loader import load_documents, validate_documents
from chunker import split_documents, validate_chunks
from embedder import create_embedder
from indexer import create_indexer, index_exists

# Настройка логирования
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('indexing.log', encoding='utf-8')
    ]
)

logger = logging.getLogger(__name__)


def main(overwrite: bool = False):
    """
    Основная функция индексации.
    """
    print("=== Local RAG Indexer ===")
    print("Начинаем процесс индексации документов...")
    
    try:
        # 1. Загрузка документов
        print("\n1. Загрузка документов из папки 'data/'...")
        documents = load_documents("data")
        
        if not documents:
            print("Ошибка: В папке 'data/' не найдено документов.")
            print("Поместите файлы (PDF, TXT, MD) в папку 'data/' и попробуйте снова.")
            return False
        
        print(f"Загружено документов: {len(documents)}")
        
        # Валидация документов
        documents = validate_documents(documents)
        
        if not documents:
            print("Ошибка: Нет валидных документов для обработки.")
            return False
        
        # 2. Разбиение на чанки
        print("\n2. Разбиение документов на смысловые чанки...")
        chunks = split_documents(
            documents, 
            chunk_size=500, 
            chunk_overlap=50
        )
        
        if not chunks:
            print("Ошибка: Не удалось создать чанки из документов.")
            return False
        
        print(f"Создано чанков: {len(chunks)}")
        
        # Валидация чанков
        chunks = validate_chunks(chunks)
        
        if not chunks:
            print("Ошибка: Нет валидных чанков для индексации.")
            return False
        
        # 3. Создание эмбеддера
        print("\n3. Инициализация эмбеддинг модели...")
        try:
            embedder = create_embedder("nomic-embed-text")
            print(f"Используется модель: {embedder.model_name}")
            
            # Тестируем подключение
            test_embedding = embedder.embed_text("test")
            if test_embedding is None:
                print("Ошибка: Не удалось создать тестовый эмбеддинг.")
                print("Убедитесь, что Ollama запущен и модель загружена.")
                return False
                
            print(f"Размерность эмбеддингов: {len(test_embedding)}")
            
        except Exception as e:
            print(f"Ошибка при инициализации эмбеддера: {e}")
            print("\nУстранение неполадок:")
            print("1. Убедитесь, что Ollama запущен: ollama serve")
            print("2. Загрузите модель: ollama pull nomic-embed-text")
            print("3. Проверьте подключение к localhost:11434")
            return False
        
        # 4. Создание и сохранение индекса
        print("\n4. Создание векторного индекса...")
        indexer = create_indexer("index")
        
        # Проверяем, существует ли индекс
        if index_exists("index"):
            if not overwrite:
                print("Внимание: Индекс уже существует.")
                response = input("Перезаписать существующий индекс? (y/n): ").strip().lower()
                if response != 'y':
                    print("Индексация отменена.")
                    return False
            else:
                print("Внимание: Индекс уже существует. Перезапись (--yes).")
            
        success = indexer.create_index(chunks, embedder)
        
        if not success:
            print("Ошибка: Не удалось создать индекс.")
            return False
        
        # 5. Вывод статистики
        print("\n5. Индексация завершена успешно!")
        print("=" * 60)
        
        stats = indexer.get_index_info()
        print(f"Статистика индекса:")
        print(f"  Всего векторов: {stats.get('total_vectors', 'N/A')}")
        print(f"  Размерность: {stats.get('embedding_dimension', 'N/A')}")
        print(f"  Директория индекса: {stats.get('index_dir', 'N/A')}")
        
        print("\nФайлы индекса:")
        index_path = Path("index")
        for file in index_path.rglob("*"):
            if file.is_file():
                size_kb = file.stat().st_size / 1024
                print(f"  {file.relative_to(index_path)} ({size_kb:.1f} KB)")
        
        print("\nДля поиска используйте:")
        print("  python -m src.searcher")
        print("  или")
        print("  from src.searcher import search_documents")
        print("  results = search_documents('ваш запрос')")
        
        return True
        
    except KeyboardInterrupt:
        print("\n\nИндексация прервана пользователем.")
        return False
        
    except Exception as e:
        logger.error(f"Критическая ошибка: {e}", exc_info=True)
        print(f"\nКритическая ошибка: {e}")
        print("Подробности в файле indexing.log")
        return False


def check_requirements():
    """Проверяет наличие необходимых зависимостей."""
    print("Проверка зависимостей...")
    
    missing = []
    
    try:
        import langchain
    except ImportError:
        missing.append("langchain")
        
    try:
        import faiss
    except ImportError:
        missing.append("faiss-cpu")
        
    try:
        import ollama
    except ImportError:
        missing.append("ollama")
        
    try:
        import pypdf
    except ImportError:
        missing.append("pypdf")
        
    if missing:
        print(f"\nОтсутствуют зависимости: {', '.join(missing)}")
        print("Установите их командой:")
        print(f"  pip install {' '.join(missing)}")
        print("или")
        print("  pip install -r requirements.txt")
        return False
    
    print("Все зависимости установлены.")
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Local RAG Indexer")
    parser.add_argument("-y", "--yes", action="store_true", help="Перезаписать индекс без запроса подтверждения")
    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("LOCAL RAG INDEXER")
    print("=" * 60)
    
    # Проверяем зависимости
    if not check_requirements():
        sys.exit(1)
    
    # Запускаем индексацию
    success = main(overwrite=args.yes)
    
    if success:
        print("\n" + "=" * 60)
        print("ИНДЕКСАЦИЯ УСПЕШНО ЗАВЕРШЕНА")
        print("=" * 60)
        sys.exit(0)
    else:
        print("\n" + "=" * 60)
        print("ИНДЕКСАЦИЯ ЗАВЕРШИЛАСЬ С ОШИБКАМИ")
        print("=" * 60)
        sys.exit(1)
