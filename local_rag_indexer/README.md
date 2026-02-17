"# Local RAG Indexer

Локальная система индексации документов (RAG Pipeline) с использованием Ollama и FAISS.

## 🎯 Возможности

- Загрузка документов из локальной папки (PDF, TXT, MD)
- Автоматическое разбиение на смысловые чанки
- Генерация векторных эмбеддингов через Ollama (модель `nomic-embed-text`)
- Сохранение векторов в FAISS и метаданных в JSON
- Поиск по индексу с ранжированием результатов

## 🛠️ Технологический стек

- **Python 3.9+**
- **Ollama** - локальный сервер для LLM и эмбеддингов
- **FAISS (CPU)** - векторная база данных
- **LangChain** - обработка документов и текста
- **PyPDF/Unstructured** - парсинг PDF документов

## 📋 Предварительные требования

### 1. Установка Ollama

Скачайте и установите Ollama с официального сайта: [https://ollama.com](https://ollama.com)

Для macOS:
```bash
brew install ollama
```

Для Linux:
```bash
curl -fsSL https://ollama.com/install.sh | sh
```

Для Windows:
Скачайте установщик с сайта.

### 2. Запуск Ollama сервера

```bash
ollama serve
```

Оставьте этот терминал открытым.

### 3. Скачивание модели эмбеддингов

В новом терминале выполните:
```bash
ollama pull nomic-embed-text
```

Эта модель будет использоваться для создания векторных представлений текста.

## 🚀 Установка и запуск

### 1. Клонирование/создание проекта

```bash
git clone <ваш-репозиторий>
cd local_rag_indexer
```

### 2. Создание виртуального окружения

```bash
python -m venv .venv
```

Активация:
- **macOS/Linux:**
  ```bash
  source .venv/bin/activate
  ```
- **Windows:**
  ```bash
  .venv\\Scripts\\activate
  ```

### 3. Установка зависимостей

```bash
pip install -r requirements.txt
```

### 4. Подготовка данных

Поместите ваши документы в папку `data/`:
- Поддерживаемые форматы: `.pdf`, `.txt`, `.md`
- Можно создавать подпапки - система рекурсивно обработает все файлы

### 5. Запуск индексации

```bash
python main.py
```

Программа:
1. Проверит доступность Ollama
2. Загрузит документы из `data/`
3. Разобьёт на чанки
4. Создаст эмбеддинги
5. Сохранит индекс в `index/faiss_index/` и метаданные в `index/metadata.json`

### 6. Тестирование поиска

```bash
python -c "from src.searcher import search_documents; results = search_documents('ваш запрос'); print(results)"
```

Или используйте интерактивный режим:
```bash
python -m src.searcher
```

## 📁 Структура проекта

```
local_rag_indexer/
├── data/                   # Исходные документы (PDF, TXT, MD)
├── index/                  # Результаты индексации
│   ├── faiss_index/       # FAISS индекс
│   └── metadata.json      # Метаданные чанков
├── src/
│   ├── __init__.py
│   ├── loader.py          # Загрузка документов
│   ├── chunker.py         # Разбиение на чанки
│   ├── embedder.py        # Работа с Ollama API
│   ├── indexer.py         # Сохранение в FAISS + JSON
│   └── searcher.py        # Поиск по индексу
├── requirements.txt       # Зависимости Python
├── main.py               # Точка входа для индексации
└── README.md             # Эта инструкция
```

## 🔧 Конфигурация

Вы можете настроить параметры в соответствующих модулях:

- `src/chunker.py`: размер чанка и перекрытие
- `src/embedder.py`: модель Ollama для эмбеддингов
- `src/indexer.py`: путь сохранения индекса

## 🐛 Устранение неполадок

### Ошибка: \"Ollama не запущен\"
Убедитесь, что Ollama сервер запущен:
```bash
ollama serve
```

### Ошибка: \"Модель не найдена\"
Скачайте модель:
```bash
ollama pull nomic-embed-text
```

### Ошибка импорта модулей
Убедитесь, что вы в виртуальном окружении и зависимости установлены:
```bash
pip install -r requirements.txt
```

### Медленная работа
- Убедитесь, что Ollama использует GPU (если доступен)
- Уменьшите размер чанков в `chunker.py`
- Используйте меньше документов для начала

## 📝 Пример использования

```python
from src.searcher import search_documents

# Поиск по индексу
results = search_documents(\"Что такое машинное обучение?\")

for result in results:
    print(f\"Документ: {result['document']}\")
    print(f\"Сходство: {result['similarity']:.4f}\")
    print(f\"Текст: {result['text'][:200]}...\\n\")
```

## 🤝 Вклад в проект

1. Форкните репозиторий
2. Создайте ветку для вашей функции
3. Внесите изменения
4. Создайте Pull Request

## 📄 Лицензия

MIT"