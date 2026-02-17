"""
Модуль для генерации векторных эмбеддингов через Ollama.
Использует модель nomic-embed-text для создания эмбеддингов.
"""

import logging
import time
from typing import List, Optional, Any
from pathlib import Path

import numpy as np
from tqdm import tqdm

# Пробуем разные способы подключения к Ollama
try:
    from langchain_ollama import OllamaEmbeddings
    LANGCHAIN_OLLAMA_AVAILABLE = True
except ImportError:
    LANGCHAIN_OLLAMA_AVAILABLE = False
    logger = logging.getLogger(__name__)
    logger.warning("langchain-ollama не установлен, пробуем прямой API")

try:
    import ollama
    OLLAMA_AVAILABLE = True
except ImportError:
    OLLAMA_AVAILABLE = False
    logger = logging.getLogger(__name__)
    logger.warning("ollama не установлен")

logger = logging.getLogger(__name__)


class OllamaEmbedder:
    """
    Класс для работы с эмбеддингами через Ollama.
    Поддерживает несколько способов подключения.
    """
    
    def __init__(self, 
                 model_name: str = "nomic-embed-text",
                 base_url: str = "http://localhost:11434",
                 timeout: int = 300):
        """
        Инициализация эмбеддера.
        
        Args:
            model_name: Название модели Ollama
            base_url: URL сервера Ollama
            timeout: Таймаут запросов в секундах
        """
        self.model_name = model_name
        self.base_url = base_url
        self.timeout = timeout
        self.embedding_dimension = 768  # Размерность для nomic-embed-text
        
        # Проверяем доступность Ollama
        self._check_ollama_availability()
        
        # Инициализируем выбранный клиент
        self.embeddings = self._initialize_embeddings()
        
        logger.info(f"Инициализирован OllamaEmbedder с моделью {model_name}")
    
    def _check_ollama_availability(self) -> None:
        """Проверяет доступность сервера Ollama и модели."""
        if not OLLAMA_AVAILABLE:
            raise ImportError(
                "Библиотека ollama не установлена. Установите: pip install ollama"
            )
        
        try:
            # Проверяем доступность сервера
            import requests
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            if response.status_code != 200:
                raise ConnectionError(
                    f"Сервер Ollama недоступен по адресу {self.base_url}. "
                    f"Убедитесь, что ollama serve запущен."
                )
            
            # Проверяем наличие модели
            models_response = ollama.list()
            models = [model.model for model in models_response.models]

            # Проверяем полное имя или имя без тега
            model_found = False
            for model in models:
                if model == self.model_name or model.startswith(self.model_name + ":"):
                    model_found = True
                    self.model_name = model  # используем полное имя
                    break

            if not model_found:
                logger.warning(
                    f"Модель {self.model_name} не найдена в Ollama. "
                    f"Доступные модели: {', '.join(models)}"
                )
                logger.info(f"Для загрузки модели выполните: ollama pull {self.model_name}")
                
                # Пробуем использовать первую доступную модель
                if models:
                    self.model_name = models[0]
                    logger.info(f"Будет использована модель: {self.model_name}")
                else:
                    raise ValueError(
                        "В Ollama нет доступных моделей. "
                        "Загрузите модель: ollama pull nomic-embed-text"
                    )
            
        except requests.exceptions.ConnectionError:
            raise ConnectionError(
                f"Не удалось подключиться к Ollama по адресу {self.base_url}. "
                f"Убедитесь, что ollama serve запущен."
            )
        except Exception as e:
            raise ConnectionError(f"Ошибка при проверке Ollama: {e}")
    
    def _initialize_embeddings(self):
        """Инициализирует клиент для эмбеддингов."""
        if LANGCHAIN_OLLAMA_AVAILABLE:
            try:
                # Используем langchain-ollama если доступен
                # Новые версии langchain-ollama не поддерживают параметр timeout
                return OllamaEmbeddings(
                    model=self.model_name,
                    base_url=self.base_url
                )
            except Exception as e:
                logger.warning(f"Не удалось инициализировать langchain-ollama: {e}")
                
        # Используем прямой API Ollama
        return None
    
    def embed_text(self, text: str) -> Optional[np.ndarray]:
        """
        Создаёт эмбеддинг для одного текста.
        
        Args:
            text: Текст для векторизации
            
        Returns:
            Векторное представление текста или None в случае ошибки
        """
        if not text or not text.strip():
            logger.warning("Попытка векторизации пустого текста")
            return None
        
        try:
            if self.embeddings is not None:
                # Используем langchain-ollama
                vector = self.embeddings.embed_query(text)
                return np.array(vector, dtype=np.float32)
            else:
                # Используем прямой API Ollama
                response = ollama.embeddings(model=self.model_name, prompt=text)
                if "embedding" in response:
                    return np.array(response["embedding"], dtype=np.float32)
                else:
                    logger.error(f"Неожиданный ответ от Ollama: {response}")
                    return None
                    
        except Exception as e:
            logger.error(f"Ошибка при создании эмбеддинга: {e}")
            return None
    
    def embed_texts(self, texts: List[str], batch_size: int = 10) -> List[Optional[np.ndarray]]:
        """
        Создаёт эмбеддинги для списка текстов.
        
        Args:
            texts: Список текстов для векторизации
            batch_size: Размер батча для обработки
            
        Returns:
            Список векторных представлений
        """
        if not texts:
            return []
        
        embeddings = []
        total_texts = len(texts)
        
        logger.info(f"Начинаем векторизацию {total_texts} текстов...")
        
        # Используем tqdm для прогресс-бара
        with tqdm(total=total_texts, desc="Векторизация", unit="текст") as pbar:
            for i in range(0, total_texts, batch_size):
                batch = texts[i:i + batch_size]
                
                try:
                    if self.embeddings is not None:
                        # Батчевая обработка через langchain
                        batch_embeddings = self.embeddings.embed_documents(batch)
                        for emb in batch_embeddings:
                            embeddings.append(np.array(emb, dtype=np.float32))
                    else:
                        # Обрабатываем по одному через прямой API
                        for text in batch:
                            emb = self.embed_text(text)
                            embeddings.append(emb)
                            
                    pbar.update(len(batch))
                    
                    # Небольшая задержка чтобы не перегружать Ollama
                    if i + batch_size < total_texts:
                        time.sleep(0.1)
                        
                except Exception as e:
                    logger.error(f"Ошибка в батче {i//batch_size + 1}: {e}")
                    # Добавляем None для неудачных эмбеддингов
                    embeddings.extend([None] * len(batch))
                    pbar.update(len(batch))
        
        # Проверяем результаты
        successful = sum(1 for emb in embeddings if emb is not None)
        failed = total_texts - successful
        
        if failed > 0:
            logger.warning(f"Не удалось создать {failed} эмбеддингов из {total_texts}")
        
        logger.info(f"Успешно создано {successful} эмбеддингов")
        return embeddings
    
    def get_embedding_dimension(self) -> int:
        """
        Возвращает размерность эмбеддингов.
        
        Returns:
            Размерность вектора
        """
        # Создаём тестовый эмбеддинг для определения размерности
        test_text = "test"
        test_embedding = self.embed_text(test_text)
        
        if test_embedding is not None:
            self.embedding_dimension = len(test_embedding)
            
        return self.embedding_dimension
    
    def validate_embeddings(self, embeddings: List[Optional[np.ndarray]]) -> List[np.ndarray]:
        """
        Проверяет и фильтрует эмбеддинги.
        
        Args:
            embeddings: Список эмбеддингов (могут быть None)
            
        Returns:
            Список валидных эмбеддингов
        """
        valid_embeddings = []
        invalid_indices = []
        
        for i, emb in enumerate(embeddings):
            if emb is None:
                invalid_indices.append(i)
                continue
                
            # Проверяем, что это numpy array
            if not isinstance(emb, np.ndarray):
                invalid_indices.append(i)
                continue
                
            # Проверяем размерность
            if len(emb.shape) != 1:
                invalid_indices.append(i)
                continue
                
            # Проверяем, что нет NaN или Inf значений
            if np.any(np.isnan(emb)) or np.any(np.isinf(emb)):
                invalid_indices.append(i)
                continue
                
            valid_embeddings.append(emb)
        
        if invalid_indices:
            logger.warning(f"Найдено {len(invalid_indices)} невалидных эмбеддингов")
            
        return valid_embeddings


def create_embedder(model_name: str = "nomic-embed-text") -> OllamaEmbedder:
    """
    Фабричная функция для создания эмбеддера.
    
    Args:
        model_name: Название модели Ollama
        
    Returns:
        Экземпляр OllamaEmbedder
    """
    return OllamaEmbedder(model_name=model_name)


if __name__ == "__main__":
    # Тестирование модуля
    import sys
    
    # Настройка логирования
    logging.basicConfig(level=logging.INFO)
    
    try:
        # Создаём эмбеддер
        embedder = create_embedder()
        
        # Тестовые тексты
        test_texts = [
            "Машинное обучение — это область искусственного интеллекта.",
            "Python популярный язык программирования для анализа данных.",
            "ОллАма позволяет запускать LLM модели локально."
        ]
        
        print(f"Используется модель: {embedder.model_name}")
        print(f"Размерность эмбеддингов: {embedder.get_embedding_dimension()}")
        
        # Тестируем одиночный эмбеддинг
        single_embedding = embedder.embed_text(test_texts[0])
        print(f"\nОдиночный эмбеддинг:")
        print(f"  Размер: {single_embedding.shape if single_embedding is not None else 'None'}")
        print(f"  Первые 5 значений: {single_embedding[:5] if single_embedding is not None else 'None'}")
        
        # Тестируем батчевую обработку
        embeddings = embedder.embed_texts(test_texts, batch_size=2)
        
        print(f"\nБатчевая обработка:")
        for i, (text, emb) in enumerate(zip(test_texts, embeddings)):
            print(f"  Текст {i+1}: {text[:50]}...")
            print(f"    Эмбеддинг: {'Успешно' if emb is not None else 'Ошибка'}")
            
    except Exception as e:
        print(f"Ошибка: {e}", file=sys.stderr)
        sys.exit(1)
