"""
Модуль для поиска по векторному индексу.
"""

import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

import numpy as np
import faiss

from embedder import OllamaEmbedder, create_embedder
from indexer import VectorIndexer, create_indexer, index_exists

logger = logging.getLogger(__name__)


class VectorSearcher:
    """
    Класс для поиска по векторному индексу.
    """
    
    def __init__(self, 
                 index_dir: str = "index",
                 model_name: str = "nomic-embed-text"):
        """
        Инициализация поисковика.
        
        Args:
            index_dir: Директория с индексом (относительно корня проекта)
            model_name: Название модели для эмбеддингов
        """
        # Преобразуем относительный путь в абсолютный относительно корня проекта
        if Path(index_dir).is_absolute():
            self.index_dir = Path(index_dir)
        else:
            # Предполагаем, что корень проекта - родительская директория от src
            project_root = Path(__file__).parent.parent
            self.index_dir = (project_root / index_dir).resolve()
            
        self.model_name = model_name
        
        self.indexer = None
        self.embedder = None
        self.index = None
        self.metadata = []
        
        # Загружаем индекс при инициализации
        self._load_components()
        
        logger.info(f"Инициализирован VectorSearcher")
        logger.info(f"  Директория индекса: {self.index_dir}")
        logger.info(f"  Модель: {model_name}")
    
    def _load_components(self) -> bool:
        """
        Загружает все необходимые компоненты.
        
        Returns:
            True если успешно, False в случае ошибки
        """
        try:
            # Проверяем существование индекса
            if not index_exists(str(self.index_dir)):
                logger.error(f"Индекс не найден в {self.index_dir}")
                logger.info("Сначала создайте индекс с помощью main.py")
                return False
            
            # Создаём индексер и загружаем индекс
            self.indexer = create_indexer(str(self.index_dir))
            if not self.indexer.load_index():
                logger.error("Не удалось загрузить индекс")
                return False
            
            # Получаем загруженные компоненты
            self.index = self.indexer.index
            self.metadata = self.indexer.metadata
            
            # Создаём эмбеддер
            self.embedder = create_embedder(self.model_name)
            
            logger.info(f"Загружен индекс с {self.index.ntotal} векторами")
            logger.info(f"Загружено {len(self.metadata)} записей метаданных")
            
            return True
            
        except Exception as e:
            logger.error(f"Ошибка при загрузке компонентов: {e}")
            return False
    
    def search(self, 
               query: str, 
               k: int = 5,
               threshold: float = 0.0) -> List[Dict[str, Any]]:
        """
        Выполняет поиск по запросу.
        
        Args:
            query: Текстовый запрос
            k: Количество возвращаемых результатов
            threshold: Порог сходства (0-1)
            
        Returns:
            Список результатов поиска
        """
        if not query or not query.strip():
            logger.warning("Пустой запрос")
            return []
        
        if self.index is None or self.embedder is None:
            logger.error("Компоненты не загружены")
            return []
        
        try:
            # Векторизуем запрос
            query_embedding = self.embedder.embed_text(query)
            
            if query_embedding is None:
                logger.error("Не удалось создать эмбеддинг для запроса")
                return []
            
            # Преобразуем в формат FAISS
            query_vector = np.array([query_embedding]).astype('float32')
            
            # Выполняем поиск
            distances, indices = self.index.search(query_vector, min(k, self.index.ntotal))
            
            # Формируем результаты
            results = []
            
            for i, (distance, idx) in enumerate(zip(distances[0], indices[0])):
                if idx == -1:  # FAISS возвращает -1 если результатов меньше чем k
                    continue
                    
                # Преобразуем расстояние в сходство (1 / (1 + distance))
                similarity = 1.0 / (1.0 + distance)
                
                # Применяем порог
                if similarity < threshold:
                    continue
                    
                # Получаем метаданные
                if 0 <= idx < len(self.metadata):
                    metadata_entry = self.metadata[idx]
                    
                    result = {
                        "rank": i + 1,
                        "similarity": float(similarity),
                        "distance": float(distance),
                        "text": metadata_entry["text"],
                        "metadata": metadata_entry["chunk_metadata"],
                        "text_length": metadata_entry["text_length"],
                        "chunk_id": metadata_entry["chunk_metadata"].get("chunk_id", idx)
                    }
                    
                    results.append(result)
                else:
                    logger.warning(f"Индекс {idx} выходит за пределы метаданных")
            
            logger.info(f"Найдено {len(results)} результатов для запроса")
            return results
            
        except Exception as e:
            logger.error(f"Ошибка при поиске: {e}")
            return []
    
    def search_batch(self, 
                    queries: List[str], 
                    k: int = 5,
                    threshold: float = 0.0) -> List[List[Dict[str, Any]]]:
        """
        Выполняет поиск для нескольких запросов.
        
        Args:
            queries: Список текстовых запросов
            k: Количество возвращаемых результатов на запрос
            threshold: Порог сходства
            
        Returns:
            Список списков результатов для каждого запроса
        """
        if not queries:
            return []
        
        all_results = []
        
        for query in queries:
            results = self.search(query, k, threshold)
            all_results.append(results)
            
        return all_results
    
    def get_similar_chunks(self, 
                          chunk_id: int, 
                          k: int = 5) -> List[Dict[str, Any]]:
        """
        Находит похожие чанки для заданного чанка.
        
        Args:
            chunk_id: ID чанка в индексе
            k: Количество возвращаемых результатов
            
        Returns:
            Список похожих чанков
        """
        if self.index is None:
            return []
        
        if chunk_id < 0 or chunk_id >= self.index.ntotal:
            logger.error(f"Неверный chunk_id: {chunk_id}")
            return []
        
        try:
            # Получаем вектор чанка из индекса
            chunk_vector = self.index.reconstruct(chunk_id).reshape(1, -1).astype('float32')
            
            # Ищем похожие векторы (исключая сам чанк)
            distances, indices = self.index.search(chunk_vector, k + 1)
            
            results = []
            
            for i, (distance, idx) in enumerate(zip(distances[0], indices[0])):
                if idx == -1 or idx == chunk_id:
                    continue
                    
                if len(results) >= k:
                    break
                    
                similarity = 1.0 / (1.0 + distance)
                
                if 0 <= idx < len(self.metadata):
                    metadata_entry = self.metadata[idx]
                    
                    result = {
                        "rank": len(results) + 1,
                        "similarity": float(similarity),
                        "distance": float(distance),
                        "text": metadata_entry["text"],
                        "metadata": metadata_entry["chunk_metadata"],
                        "chunk_id": idx
                    }
                    
                    results.append(result)
            
            return results
            
        except Exception as e:
            logger.error(f"Ошибка при поиске похожих чанков: {e}")
            return []
    
    def get_index_stats(self) -> Dict[str, Any]:
        """
        Возвращает статистику индекса.
        
        Returns:
            Словарь со статистикой
        """
        if self.indexer is None:
            return {"error": "Индексер не инициализирован"}
        
        return self.indexer.get_index_info()
    
    def print_results(self, results: List[Dict[str, Any]], max_text_length: int = 200) -> None:
        """
        Выводит результаты поиска в читаемом формате.
        
        Args:
            results: Результаты поиска
            max_text_length: Максимальная длина отображаемого текста
        """
        if not results:
            print("Результаты не найдены")
            return
        
        print(f"\nНайдено результатов: {len(results)}")
        print("=" * 80)
        
        for i, result in enumerate(results, 1):
            print(f"\nРезультат #{i} (сходство: {result['similarity']:.4f})")
            print(f"Файл: {result['metadata'].get('filename', 'unknown')}")
            print(f"Источник: {result['metadata'].get('source', 'unknown')}")
            print(f"Чанк ID: {result['chunk_id']}")
            print(f"Длина текста: {result['text_length']} символов")
            print(f"Текст:\n{result['text'][:max_text_length]}..." if len(result['text']) > max_text_length else f"Текст:\n{result['text']}")
            print("-" * 40)


def create_searcher(index_dir: str = "index") -> Optional[VectorSearcher]:
    """
    Фабричная функция для создания поисковика.
    
    Args:
        index_dir: Директория с индексом (относительно корня проекта)
        
    Returns:
        Экземпляр VectorSearcher или None в случае ошибки
    """
    try:
        return VectorSearcher(index_dir=index_dir)
    except Exception as e:
        logger.error(f"Ошибка при создании поисковика: {e}")
        return None


def search_documents(query: str, 
                     k: int = 5, 
                     threshold: float = 0.0,
                     index_dir: str = "index") -> List[Dict[str, Any]]:
    """
    Упрощённая функция для поиска документов.
    
    Args:
        query: Текстовый запрос
        k: Количество результатов
        threshold: Порог сходства
        index_dir: Директория с индексом
        
    Returns:
        Список результатов поиска
    """
    searcher = create_searcher(index_dir)
    
    if searcher is None:
        logger.error("Не удалось создать поисковик")
        return []
    
    return searcher.search(query, k, threshold)


if __name__ == "__main__":
    # Интерактивный режим поиска
    import sys
    
    # Настройка логирования
    logging.basicConfig(level=logging.INFO)
    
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