"""
Модуль для загрузки документов из локальной файловой системы.
Поддерживает форматы: PDF, TXT, MD.
"""

import os
from pathlib import Path
from typing import List, Dict, Any, Optional
import logging

# Для обработки PDF
from pypdf import PdfReader

# Для обработки различных форматов
# from unstructured.partition.auto import partition  # временно отключено из-за проблем с зависимостями

logger = logging.getLogger(__name__)


def load_documents(data_dir: str = "../data") -> List[Dict[str, Any]]:
    """
    Загружает все документы из указанной директории.
    
    Args:
        data_dir: Путь к директории с документами
        
    Returns:
        Список словарей с документами и метаданными
        
    Raises:
        ValueError: Если директория не существует или пуста
    """
    data_path = Path(data_dir).resolve()
    
    # Проверка существования директории
    if not data_path.exists():
        raise ValueError(f"Директория {data_path} не существует")
    
    if not data_path.is_dir():
        raise ValueError(f"{data_path} не является директорией")
    
    # Поиск всех поддерживаемых файлов
    supported_extensions = {'.pdf', '.txt', '.md', '.docx', '.pptx'}
    files = []
    
    for ext in supported_extensions:
        files.extend(data_path.rglob(f"*{ext}"))
    
    if not files:
        logger.warning(f"В директории {data_path} не найдено поддерживаемых файлов")
        return []
    
    logger.info(f"Найдено {len(files)} файлов для обработки")
    
    documents = []
    
    for file_path in files:
        try:
            doc = load_single_document(file_path)
            if doc:
                documents.append(doc)
                logger.debug(f"Успешно загружен: {file_path.name}")
        except Exception as e:
            logger.error(f"Ошибка при загрузке {file_path}: {e}")
    
    logger.info(f"Успешно загружено {len(documents)} документов")
    return documents


def load_single_document(file_path: Path) -> Optional[Dict[str, Any]]:
    """
    Загружает один документ из файла.
    
    Args:
        file_path: Путь к файлу
        
    Returns:
        Словарь с содержимым документа и метаданными или None в случае ошибки
    """
    try:
        # Определяем тип файла по расширению
        ext = file_path.suffix.lower()
        
        # Метаданные документа
        metadata = {
            "source": str(file_path),
            "filename": file_path.name,
            "extension": ext,
            "size": file_path.stat().st_size,
            "modified": file_path.stat().st_mtime
        }
        
        # Загрузка содержимого в зависимости от формата
        if ext == '.pdf':
            content = load_pdf(file_path)
        elif ext in {'.txt', '.md'}:
            content = load_text_file(file_path)
        else:
            # Используем unstructured для других форматов
            # content = load_with_unstructured(file_path)  # временно отключено
            logger.warning(f"Формат {ext} не поддерживается без библиотеки unstructured")
            return None

        if not content or not content.strip():
            logger.warning(f"Файл {file_path} пуст или не содержит текста")
            return None
        
        return {
            "content": content,
            "metadata": metadata
        }
        
    except Exception as e:
        logger.error(f"Ошибка при загрузке файла {file_path}: {e}")
        return None


def load_pdf(file_path: Path) -> str:
    """
    Загружает текст из PDF файла.
    
    Args:
        file_path: Путь к PDF файлу
        
    Returns:
        Текст из PDF
    """
    try:
        # Используем pypdf для чтения PDF
        reader = PdfReader(file_path)
        text_parts = []
        
        for page_num, page in enumerate(reader.pages, 1):
            page_text = page.extract_text()
            if page_text:
                text_parts.append(f"--- Страница {page_num} ---\n{page_text}")
        
        return "\n\n".join(text_parts)
    
    except Exception as e:
        logger.error(f"Ошибка при чтении PDF {file_path}: {e}")
        # Пробуем unstructured как запасной вариант
        # return load_with_unstructured(file_path)  # временно отключено
        return ""


def load_text_file(file_path: Path) -> str:
    """
    Загружает текст из текстового файла (TXT, MD).
    
    Args:
        file_path: Путь к текстовому файлу
        
    Returns:
        Текст из файла
    """
    try:
        # Определяем кодировку
        encodings = ['utf-8', 'cp1251', 'iso-8859-1']
        
        for encoding in encodings:
            try:
                with open(file_path, 'r', encoding=encoding) as f:
                    return f.read()
            except UnicodeDecodeError:
                continue
        
        # Если ни одна кодировка не подошла, пробуем бинарный режим
        with open(file_path, 'rb') as f:
            return f.read().decode('utf-8', errors='ignore')
            
    except Exception as e:
        logger.error(f"Ошибка при чтении текстового файла {file_path}: {e}")
        return ""


# def load_with_unstructured(file_path: Path) -> str:
#     """
#     Загружает документ с помощью библиотеки unstructured.
#     Поддерживает множество форматов: DOCX, PPTX, HTML и др.
#
#     Args:
#         file_path: Путь к файлу
#
#     Returns:
#         Текст из документа
#     """
#     try:
#         elements = partition(str(file_path))
#         text_parts = []
#
#         for element in elements:
#             if hasattr(element, 'text') and element.text:
#                 text_parts.append(element.text)
#
#         return "\n".join(text_parts)
#
#     except Exception as e:
#         logger.error(f"Ошибка при использовании unstructured для {file_path}: {e}")
#         return ""


def validate_documents(documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Проверяет и фильтрует загруженные документы.
    
    Args:
        documents: Список загруженных документов
        
    Returns:
        Отфильтрованный список валидных документов
    """
    valid_docs = []
    
    for doc in documents:
        if not doc:
            continue
            
        content = doc.get("content", "")
        metadata = doc.get("metadata", {})
        
        # Проверяем, что документ не пустой
        if not content or not content.strip():
            logger.warning(f"Пропущен пустой документ: {metadata.get('filename', 'unknown')}")
            continue
        
        # Проверяем минимальную длину
        if len(content.strip()) < 10:
            logger.warning(f"Пропущен слишком короткий документ: {metadata.get('filename', 'unknown')}")
            continue
        
        valid_docs.append(doc)
    
    logger.info(f"После валидации осталось {len(valid_docs)} документов")
    return valid_docs


if __name__ == "__main__":
    # Тестирование модуля
    import sys
    
    # Настройка логирования
    logging.basicConfig(level=logging.INFO)
    
    try:
        docs = load_documents()
        print(f"Загружено документов: {len(docs)}")
        
        for i, doc in enumerate(docs[:3]):  # Показываем первые 3
            print(f"\nДокумент {i+1}:")
            print(f"  Файл: {doc['metadata']['filename']}")
            print(f"  Размер текста: {len(doc['content'])} символов")
            print(f"  Первые 200 символов: {doc['content'][:200]}...")
            
    except Exception as e:
        print(f"Ошибка: {e}", file=sys.stderr)
        sys.exit(1)