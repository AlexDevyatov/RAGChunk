"""
Модуль для сохранения векторов в FAISS и метаданных в JSON.
"""

import json
import logging
import pickle
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime

import numpy as np
import faiss

from .embedder import OllamaEmbedder

logger = logging.getLogger(__name__)


class VectorIndexer:
    """
    Класс для создания и сохранения векторного индекса.
    """
    
    def __init__(self, 
                 index_dir: str = "../index",
                 faiss_index_name: str = "faiss_index",
                 metadata_file: str = "metadata.json"):
        """
        Инициализация индексера.
        
        Args:
            index_dir: Директория для сохранения индекса
            faiss_index_name: Название папки с FAISS индексом
            metadata_file: Название файла с метаданными
        """
        self.index_dir = Path(index_dir).resolve()
        self.faiss_index_path = self.index_dir / faiss_index_name
        self.metadata_path = self.index_dir / metadata_file
        
        # Создаём директории если не существуют
        self.faiss_index_path.mkdir(parents=True, exist_ok=True)
        
        self.index = None
        self.metadata = []
        self.embedding_dimension = None
        
        logger.info(f"Инициализирован VectorIndexer")
        logger.info(f"  Директория индекса: {self.index_dir}")
        logger.info(f"  Путь к FAISS: {self.faiss_index_path}")
        logger.info(f"  Файл метаданных: {self.metadata_path}")
    
    def create_index(self, 
                    chunks: List[Dict[str, Any]], 
                    embedder: OllamaEmbedder,
                    save_interval: int = 100) -> bool:
        """
        Создаёт индекс из чанков.
        
        Args:
            chunks: Список чанков
            embedder: Эмбеддер для векторизации
            save_interval: Интервал автосохранения
            
        Returns:
            True если успешно, False в случае ошибки
        """
        if not chunks:
            logger.error("Нет чанков для индексации")
            return False
        
        try:
            # Извлекаем тексты из чанков
            texts = [chunk["content"] for chunk in chunks]
            total_chunks = len(texts)
            
            logger.info(f"Начинаем индексацию {total_chunks} чанков...")
            
            # Создаём эмбеддинги
            embeddings = embedder.embed_texts(texts)
            
            # Фильтруем валидные эмбеддинги
            valid_embeddings = embedder.validate_embeddings(embeddings)
            valid_indices = [i for i, emb in enumerate(embeddings) if emb is not None]
            
            if not valid_embeddings:
                logger.error("Не удалось создать ни одного валидного эмбеддинга")
                return False
            
            # Сохраняем только валидные чанки
            valid_chunks = [chunks[i] for i in valid_indices]
            
            # Определяем размерность эмбеддингов
            self.embedding_dimension = len(valid_embeddings[0])
            
            logger.info(f"Успешно создано {len(valid_embeddings)} эмбеддингов")
            logger.info(f"Размерность эмбеддингов: {self.embedding_dimension}")
            
            # Создаём FAISS индекс
            self._create_faiss_index(valid_embeddings)
            
            # Подготавливаем метаданные
            self._prepare_metadata(valid_chunks, valid_embeddings)
            
            # Сохраняем индекс
            success = self.save_index()
            
            if success:
                logger.info(f"Индекс успешно создан и сохранён")
                self._print_statistics()
            
            return success
            
        except Exception as e:
            logger.error(f"Ошибка при создании индекса: {e}")
            return False
    
    def _create_faiss_index(self, embeddings: List[np.ndarray]) -> None:
        """
        Создаёт FAISS индекс из эмбеддингов.
        
        Args:
            embeddings: Список векторных представлений
        """
        # Преобразуем список в матрицу
        embedding_matrix = np.vstack(embeddings).astype('float32')
        
        # Создаём индекс FAISS (FlatL2 для точного поиска)
        self.index = faiss.IndexFlatL2(self.embedding_dimension)
        
        # Добавляем векторы в индекс
        self.index.add(embedding_matrix)
        
        logger.info(f"Создан FAISS индекс с {self.index.ntotal} векторами")
    
    def _prepare_metadata(self, 
                         chunks: List[Dict[str, Any]], 
                         embeddings: List[np.ndarray]) -> None:
        """
        Подготавливает метаданные для сохранения.
        
        Args:
            chunks: Список чанков
            embeddings: Список эмбеддингов
        """
        self.metadata = []
        
        for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
            metadata_entry = {
                "id": i,
                "chunk_metadata": chunk["metadata"],
                "text": chunk["content"],
                "text_length": len(chunk["content"]),
                "embedding_norm": float(np.linalg.norm(embedding)),
                "indexed_at": datetime.now().isoformat()
            }
            self.metadata.append(metadata_entry)
        
        logger.info(f"Подготовлено {len(self.metadata)} записей метаданных")
    
    def save_index(self) -> bool:
        """
        Сохраняет индекс и метаданные на диск.
        
        Returns:
            True если успешно, False в случае ошибки
        """
        if self.index is None or not self.metadata:
            logger.error("Нет данных для сохранения")
            return False
        
        try:
            # Сохраняем FAISS индекс
            faiss_file = self.faiss_index_path / "index.faiss"
            faiss.write_index(self.index, str(faiss_file))
            
            # Сохраняем метаданные
            with open(self.metadata_path, 'w', encoding='utf-8') as f:
                json.dump({
                    "metadata": self.metadata,
                    "index_info": {
                        "total_vectors": self.index.ntotal,
                        "embedding_dimension": self.embedding_dimension,
                        "index_type": "IndexFlatL2",
                        "created_at": datetime.now().isoformat(),
                        "version": "1.0"
                    }
                }, f, ensure_ascii=False, indent=2)
            
            # Сохраняем дополнительную информацию о индексе
            self._save_index_info()
            
            logger.info(f"Индекс сохранён в {self.index_dir}")
            return True
            
        except Exception as e:
            logger.error(f"Ошибка при сохранении индекса: {e}")
            return False
    
    def _save_index_info(self) -> None:
        """Сохраняет дополнительную информацию об индексе."""
        try:
            info = {
                "faiss_index_size": self.index.ntotal,
                "embedding_dimension": self.embedding_dimension,
                "metadata_entries": len(self.metadata),
                "saved_at": datetime.now().isoformat(),
                "faiss_file": str(self.faiss_index_path / "index.faiss"),
                "metadata_file": str(self.metadata_path)
            }
            
            info_file = self.index_dir / "index_info.json"
            with open(info_file, 'w', encoding='utf-8') as f:
                json.dump(info, f, indent=2)
                
        except Exception as e:
            logger.warning(f"Не удалось сохранить информацию об индексе: {e}")
    
    def load_index(self) -> bool:
        """
        Загружает индекс с диска.
        
        Returns:
            True если успешно, False в случае ошибки
        """
        try:
            faiss_file = self.faiss_index_path / "index.faiss"
            
            if not faiss_file.exists():
                logger.error(f"FAISS файл не найден: {faiss_file}")
                return False
            
            if not self.metadata_path.exists():
                logger.error(f"Файл метаданных не найден: {self.metadata_path}")
                return False
            
            # Загружаем FAISS индекс
            self.index = faiss.read_index(str(faiss_file))
            
            # Загружаем метаданные
            with open(self.metadata_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                self.metadata = data["metadata"]
                
                # Получаем размерность из метаданных
                if "index_info" in data:
                    self.embedding_dimension = data["index_info"].get("embedding_dimension")
                
            logger.info(f"Загружен индекс с {self.index.ntotal} векторами")
            logger.info(f"Загружено {len(self.metadata)} записей метаданных")
            
            return True
            
        except Exception as e:
            logger.error(f"Ошибка при загрузке индекса: {e}")
            return False
    
    def _print_statistics(self) -> None:
        """Выводит статистику созданного индекса."""
        if not self.metadata:
            return
        
        # Статистика по документам
        unique_files = set()
        total_text_length = 0
        
        for entry in self.metadata:
            metadata = entry["chunk_metadata"]
            unique_files.add(metadata.get("source", "unknown"))
            total_text_length += entry["text_length"]
        
        avg_text_length = total_text_length / len(self.metadata)
        
        logger.info("Статистика индекса:")
        logger.info(f"  Уникальных файлов: {len(unique_files)}")
        logger.info(f"  Всего чанков: {len(self.metadata)}")
        logger.info(f"  Средняя длина чанка: {avg_text_length:.1f} символов")
        logger.info(f"  Общий размер текста: {total_text_length} символов")
        
        # Статистика по эмбеддингам
        if self.metadata and "embedding_norm" in self.metadata[0]:
            norms = [entry["embedding_norm"] for entry in self.metadata]
            avg_norm = sum(norms) / len(norms)
            min_norm = min(norms)
            max_norm = max(norms)
            
            logger.info(f"  Средняя норма эмбеддинга: {avg_norm:.4f}")
            logger.info(f"  Минимальная норма: {min_norm:.4f}")
            logger.info(f"  Максимальная норма: {max_norm:.4f}")
    
    def get_index_info(self) -> Dict[str, Any]:
        """
        Возвращает информацию о загруженном индексе.
        
        Returns:
            Словарь с информацией об индексе
        """
        if self.index is None:
            return {"error": "Индекс не загружен"}
        
        return {
            "total_vectors": self.index.ntotal,
            "embedding_dimension": self.embedding_dimension,
            "metadata_count": len(self.metadata),
            "index_type": type(self.index).__name__,
            "index_dir": str(self.index_dir)
        }


def create_indexer(index_dir: str = "../index") -> VectorIndexer:
    """
    Фабричная функция для создания индексера.
    
    Args:
        index_dir: Директория для сохранения индекса
        
    Returns:
        Экземпляр VectorIndexer
    """
    return VectorIndexer(index_dir=index_dir)


def index_exists(index_dir: str = "../index") -> bool:
    """
    Проверяет, существует ли индекс.
    
    Args:
        index_dir: Директория с индексом
        
    Returns:
        True если индекс существует
    """
    index_path = Path(index_dir).resolve()
    faiss_file = index_path / "faiss_index" / "index.faiss"
    metadata_file = index_path / "metadata.json"
    
    return faiss_file.exists() and metadata_file.exists()


if __name__ == "__main__":
    # Тестирование модуля
    import sys
    import numpy as np
    
    # Настройка логирования
    logging.basicConfig(level=logging.INFO)
    
    try:
        # Создаём тестовые данные
        test_chunks = []
        for i in range(10):
            test_chunks.append({
                "content": f"Тестовый чанк номер {i} с некоторым содержанием.",
                "metadata": {
                    "source": f"test_{i}.txt",
                    "filename": f"test_{i}.txt",
                    "chunk_id": i
                }
            })
        
        # Создаём индексер
        indexer = create_indexer("../test_index")
        
        # Создаём тестовый эмбеддер (в реальном использовании будет настоящий)
        class TestEmbedder:
            def embed_texts(self, texts):
                # Возвращаем случайные эмбеддинги для теста
                return [np.random.randn(768).astype('float32') for _ in texts]
            
            def validate_embeddings(self, embeddings):
                return embeddings
        
        test_embedder = TestEmbedder()
        
        # Создаём индекс
        success = indexer.create_index(test_chunks, test_embedder)
        
        if success:
            print("Индекс успешно создан")
            
            # Загружаем индекс
            load_success = indexer.load_index()
            if load_success:
                print("Индекс успешно загружен")
                info = indexer.get_index_info()
                print(f"Информация об индексе: {info}")
            
            # Проверяем существование индекса
            exists = index_exists("../test_index")
            print(f"Индекс существует: {exists}")
            
            # Очистка тестовых файлов
            import shutil
            shutil.rmtree("../test_index", ignore_errors=True)
            
    except Exception as e:
        print(f"Ошибка: {e}", file=sys.stderr)
        sys.exit(1)"