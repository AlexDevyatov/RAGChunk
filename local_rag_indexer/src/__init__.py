"""
Local RAG Indexer - пакет для локальной индексации документов.

Модули:
- loader: Загрузка документов из файлов
- chunker: Разбиение текста на чанки
- embedder: Генерация эмбеддингов через Ollama
- indexer: Сохранение индекса в FAISS
- searcher: Поиск по индексу
"""

__version__ = "1.0.0"
__author__ = "Local RAG Indexer Team"