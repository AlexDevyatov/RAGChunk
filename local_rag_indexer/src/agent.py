"""
Модуль агента с двумя режимами: с RAG и без RAG.
Генерация ответов выполняется через DeepSeek API (OpenAI-совместимый).
"""

import logging
import os
import json
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, asdict
from datetime import datetime
import asyncio
import sys
from pathlib import Path

try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OpenAI = None
    OPENAI_AVAILABLE = False

# DeepSeek API
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_DEFAULT_MODEL = "deepseek-chat"
DEEPSEEK_API_KEY_DEFAULT = "sk-6f8d86271688434d8500401d61ec3aa7"

# Добавляем путь к модулям проекта
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.searcher import VectorSearcher, create_searcher
from src.embedder import OllamaEmbedder, create_embedder

logger = logging.getLogger(__name__)


@dataclass
class Answer:
    """Класс для хранения ответа модели."""
    question: str
    answer: str
    context: Optional[str] = None
    sources: List[Dict[str, Any]] = None
    model: str = "deepseek-chat"
    mode: str = "direct"  # 'direct' или 'rag'
    timestamp: str = None
    processing_time: float = 0.0
    confidence: float = 1.0
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now().isoformat()
        if self.sources is None:
            self.sources = []
    
    @property
    def context_length(self) -> int:
        """Длина контекста в символах."""
        return len(self.context) if self.context else 0

    def to_dict(self) -> Dict[str, Any]:
        """Преобразует ответ в словарь."""
        return asdict(self)


@dataclass
class ComparisonResult:
    """Класс для хранения результатов сравнения."""
    question: str
    rag_answer: Answer
    direct_answer: Answer
    timestamp: str = None
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now().isoformat()
    
    @property
    def rag_has_sources(self) -> bool:
        """Проверяет, есть ли источники в RAG-ответе."""
        return bool(self.rag_answer.sources)
    
    @property
    def rag_context_length(self) -> int:
        """Возвращает длину контекста в RAG-ответе."""
        return len(self.rag_answer.context) if self.rag_answer.context else 0
    
    def to_dict(self) -> Dict[str, Any]:
        """Преобразует результат сравнения в словарь."""
        return {
            "question": self.question,
            "rag_answer": self.rag_answer.to_dict(),
            "direct_answer": self.direct_answer.to_dict(),
            "timestamp": self.timestamp,
            "comparison": {
                "rag_has_sources": self.rag_has_sources,
                "rag_context_length": self.rag_context_length,
                "answer_length_diff": len(self.rag_answer.answer) - len(self.direct_answer.answer),
                "processing_time_diff": self.rag_answer.processing_time - self.direct_answer.processing_time
            }
        }


class DualModeAgent:
    """
    Агент с двумя режимами: с RAG и без RAG.
    """
    
    def __init__(self, 
                 llm_model: str = DEEPSEEK_DEFAULT_MODEL,
                 rag_index_dir: str = "index",
                 embedder_model: str = "nomic-embed-text",
                 api_key: Optional[str] = None):
        """
        Инициализация агента.
        
        Args:
            llm_model: Название модели DeepSeek (deepseek-chat, deepseek-reasoner и т.д.)
            rag_index_dir: Директория с индексом RAG
            embedder_model: Название модели для эмбеддингов (Ollama)
            api_key: API ключ DeepSeek (если не задан — берётся из DEEPSEEK_API_KEY)
        """
        self.llm_model = llm_model
        self.rag_index_dir = rag_index_dir
        self.embedder_model = embedder_model
        self._api_key = (api_key or os.getenv("DEEPSEEK_API_KEY") or DEEPSEEK_API_KEY_DEFAULT).strip()
        
        # Проверяем доступность DeepSeek API
        self._check_deepseek_availability()
        
        # Инициализируем RAG-компоненты
        self.searcher = None
        self._init_rag_components()
        
        # Промпты
        self.rag_prompt_template = """
Используй следующий контекст для ответа на вопрос.
Если в контексте нет информации для ответа, скажи "Я не нашел информации по этому вопросу в предоставленных документах" и затем дай общий ответ на основе своих знаний.

Контекст:
{context}

Вопрос: {question}

Ответь подробно и информативно:
"""
        
        self.direct_prompt_template = """
Ответь на следующий вопрос подробно и информативно:

Вопрос: {question}

Ответ:
"""
        
        logger.info(f"Инициализирован DualModeAgent")
        logger.info(f"  LLM модель: {llm_model}")
        logger.info(f"  RAG индекс: {rag_index_dir}")
        logger.info(f"  Модель эмбеддингов: {embedder_model}")
    
    def _check_deepseek_availability(self):
        """Проверяет наличие API ключа и библиотеки для DeepSeek API."""
        if not OPENAI_AVAILABLE:
            raise ImportError(
                "Библиотека openai не установлена. Установите: pip install openai"
            )
        if not self._api_key:
            raise ValueError(
                "Не задан API ключ DeepSeek. Установите DEEPSEEK_API_KEY или передайте api_key в create_agent()."
            )
        self._openai_client = OpenAI(
            api_key=self._api_key,
            base_url=DEEPSEEK_BASE_URL,
        )
    
    def _init_rag_components(self):
        """Инициализирует компоненты RAG."""
        try:
            self.searcher = create_searcher(self.rag_index_dir)
            if self.searcher is None:
                logger.warning("Не удалось загрузить RAG индекс. Режим RAG будет недоступен.")
        except Exception as e:
            logger.error(f"Ошибка при инициализации RAG: {e}")
    
    def _format_context(self, chunks: List[Dict[str, Any]]) -> str:
        """
        Форматирует найденные чанки в контекст для промпта.
        
        Args:
            chunks: Список найденных чанков
            
        Returns:
            Отформатированный контекст
        """
        if not chunks:
            return "Контекст не найден."
        
        context_parts = []
        for i, chunk in enumerate(chunks, 1):
            source = chunk['metadata'].get('filename', 'Неизвестный источник')
            text = chunk['text']
            similarity = chunk.get('similarity', 0)
            
            context_parts.append(
                f"[Источник {i}: {source}, сходство: {similarity:.3f}]\n{text}\n"
            )
        
        return "\n".join(context_parts)
    
    def _generate_answer(self, prompt: str) -> Tuple[str, float]:
        """
        Генерирует ответ с помощью DeepSeek API.
        
        Args:
            prompt: Промпт для модели
            
        Returns:
            Кортеж (ответ, время обработки в секундах)
        """
        import time
        
        start_time = time.time()
        
        try:
            response = self._openai_client.chat.completions.create(
                model=self.llm_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=1000,
            )
            text = (response.choices[0].message.content or "").strip()
            processing_time = time.time() - start_time
            return text, processing_time
            
        except Exception as e:
            logger.error(f"Ошибка при генерации ответа: {e}")
            processing_time = time.time() - start_time
            return f"Ошибка при генерации ответа: {e}", processing_time
    
    async def answer_with_rag(self, question: str) -> Answer:
        """
        Отвечает на вопрос с использованием RAG.
        
        Args:
            question: Вопрос пользователя
            
        Returns:
            Ответ с контекстом и источниками
        """
        start_time = datetime.now()
        
        # Проверяем доступность RAG
        if self.searcher is None:
            return Answer(
                question=question,
                answer="Режим RAG недоступен. Не удалось загрузить индекс.",
                mode="rag",
                processing_time=0.0,
                confidence=0.0
            )
        
        # 1. Поиск релевантных чанков
        chunks = self.searcher.search(question, k=3, threshold=0.3)
        
        # 2. Форматирование контекста
        context = self._format_context(chunks) if chunks else "Релевантные документы не найдены."
        
        # 3. Создание промпта с контекстом
        prompt = self.rag_prompt_template.format(
            context=context,
            question=question
        )
        
        # 4. Генерация ответа
        answer_text, processing_time = self._generate_answer(prompt)
        
        # 5. Создание объекта Answer
        return Answer(
            question=question,
            answer=answer_text,
            context=context,
            sources=chunks,
            model=self.llm_model,
            mode="rag",
            processing_time=processing_time,
            confidence=len(chunks) / 3.0 if chunks else 0.0
        )
    
    async def answer_without_rag(self, question: str) -> Answer:
        """
        Отвечает на вопрос напрямую, без RAG.
        
        Args:
            question: Вопрос пользователя
            
        Returns:
            Ответ без контекста
        """
        # 1. Создание промпта
        prompt = self.direct_prompt_template.format(question=question)
        
        # 2. Генерация ответа
        answer_text, processing_time = self._generate_answer(prompt)
        
        # 3. Создание объекта Answer
        return Answer(
            question=question,
            answer=answer_text,
            model=self.llm_model,
            mode="direct",
            processing_time=processing_time
        )
    
    async def compare_answers(self, question: str) -> ComparisonResult:
        """
        Сравнивает ответы с RAG и без RAG.
        
        Args:
            question: Вопрос пользователя
            
        Returns:
            Результат сравнения
        """
        # Запускаем оба режима параллельно
        rag_task = asyncio.create_task(self.answer_with_rag(question))
        direct_task = asyncio.create_task(self.answer_without_rag(question))
        
        # Ждем оба ответа
        rag_answer, direct_answer = await asyncio.gather(rag_task, direct_task)
        
        # Создаем результат сравнения
        return ComparisonResult(
            question=question,
            rag_answer=rag_answer,
            direct_answer=direct_answer
        )
    
    def get_status(self) -> Dict[str, Any]:
        """
        Возвращает статус агента.
        
        Returns:
            Словарь со статусом
        """
        return {
            "llm_model": self.llm_model,
            "rag_available": self.searcher is not None,
            "rag_index_dir": self.rag_index_dir,
            "embedder_model": self.embedder_model,
            "llm_backend": "deepseek"
        }


def create_agent(llm_model: str = DEEPSEEK_DEFAULT_MODEL,
                 rag_index_dir: str = "index",
                 api_key: Optional[str] = None) -> DualModeAgent:
    """
    Фабричная функция для создания агента.
    
    Args:
        llm_model: Название модели DeepSeek (deepseek-chat и т.д.)
        rag_index_dir: Директория с индексом RAG
        api_key: API ключ DeepSeek (по умолчанию из DEEPSEEK_API_KEY)
        
    Returns:
        Экземпляр DualModeAgent
    """
    return DualModeAgent(
        llm_model=llm_model,
        rag_index_dir=rag_index_dir,
        api_key=api_key,
    )


if __name__ == "__main__":
    # Тестирование модуля
    import sys
    
    # Настройка логирования
    logging.basicConfig(level=logging.INFO)
    
    async def test_agent():
        print("=== Тестирование DualModeAgent ===\n")
        
        try:
            # Создаем агента
            agent = create_agent()
            
            # Показываем статус
            status = agent.get_status()
            print("Статус агента:")
            for key, value in status.items():
                print(f"  {key}: {value}")
            print()
            
            # Тестовый вопрос
            test_question = "Что такое машинное обучение?"
            
            print(f"Вопрос: {test_question}\n")
            
            # Тестируем режим без RAG
            print("1. Тестируем режим без RAG...")
            direct_answer = await agent.answer_without_rag(test_question)
            print(f"Ответ (без RAG):")
            print(f"  Время обработки: {direct_answer.processing_time:.2f} сек")
            print(f"  Длина ответа: {len(direct_answer.answer)} символов")
            print(f"  Ответ: {direct_answer.answer[:200]}...\n")
            
            # Тестируем режим с RAG
            print("2. Тестируем режим с RAG...")
            rag_answer = await agent.answer_with_rag(test_question)
            print(f"Ответ (с RAG):")
            print(f"  Время обработки: {rag_answer.processing_time:.2f} сек")
            print(f"  Найдено источников: {len(rag_answer.sources)}")
            print(f"  Длина контекста: {rag_answer.context_length}")
            print(f"  Длина ответа: {len(rag_answer.answer)} символов")
            print(f"  Ответ: {rag_answer.answer[:200]}...\n")
            
            # Тестируем сравнение
            print("3. Тестируем сравнение...")
            comparison = await agent.compare_answers(test_question)
            comparison_dict = comparison.to_dict()
            
            print(f"Сравнение ответов:")
            print(f"  RAG имеет источники: {comparison.rag_has_sources}")
            print(f"  Разница длины ответов: {comparison_dict['comparison']['answer_length_diff']}")
            print(f"  Разница времени обработки: {comparison_dict['comparison']['processing_time_diff']:.2f} сек")
            
        except Exception as e:
            print(f"Ошибка: {e}")
            sys.exit(1)
    
    # Запускаем тест
    asyncio.run(test_agent())