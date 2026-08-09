# AI-Книжный Клуб: План Реализации

## 1. Цель Проекта

Создать локального AI-помощника для выбора книг. Пользователь задает вопрос в свободной форме, например:

> Посоветуй захватывающий научно-фантастический роман, в котором есть неожиданный сюжетный поворот.

Система ищет релевантные отзывы и описания книг в локальной базе, извлекает полезный контекст и генерирует персонализированную рекомендацию через локальную LLM.

Главная цель MVP: получить работающий end-to-end сценарий на dev-сервере:

1. Подготовить датасет с книгами и отзывами (subset для Baseline, scale-up позже).
2. Построить локальный векторный индекс.
3. Найти релевантные отзывы по пользовательскому запросу.
4. Сгенерировать рекомендацию через Ollama.
5. Показать результат в Streamlit-интерфейсе.

## 2. Среда Разработки И Ограничения

Основная разработка ведётся на **dev-сервере** (без облачных ML/API-сервисов). Все компоненты — локальные: Chroma, Ollama, Streamlit.

### Текущие ресурсы сервера

| Ресурс | Значение | Влияние на проект |
| --- | --- | --- |
| CPU | 6 ядер, x86_64 (AMD EPYC) | Embeddings и Ollama работают на CPU |
| RAM | ~11 GB | Достаточно для subset и индексации; полный датасет — с batch-контролем |
| GPU | нет | LLM и sentence-transformers без CUDA-ускорения |
| Диск | локальное хранилище | Chroma-индекс и CSV/JSONL на диске |

### Базовые допущения

- Все сервисы запускаются на сервере (или локально у разработчика).
- База данных на MVP хранится в файловом виде через Chroma.
- LLM запускается через Ollama.
- Внешние API Goodreads или Amazon на первом этапе не обязательны.
- Исходные данные уже есть: Amazon Reviews + Google Books metadata (см. раздел «Данные»).
- Приоритет: простота, воспроизводимость и понятная структура проекта.

### Рекомендации под текущее железо (CPU-only, 11 GB RAM)

- Для LLM использовать **7B/8B** модели в quantized-вариантах (`mistral`, `llama3.1:8b`).
- Модели **13B+** без GPU не рекомендуются — inference будет слишком медленным.
- **Baseline MVP:** subset **20 000–50 000** отзывов после join и фильтров (быстрая отладка pipeline).
- **Scale-up:** **200k → 1M → 3M** отзывов — после стабильного end-to-end, с замером времени индексации и latency.
- Batch size для индексации: **64–128** документов (выше, чем на ноутбуке, но следить за RAM).
- Reranker и hybrid search — после Baseline; лёгкий cross-encoder можно попробовать на этапе Good.
- EDA и подготовка данных: **Polars** (уже используется в ноутбуке) — удобно для 3M строк.

### Python-окружение

| Параметр | Значение |
| --- | --- |
| Python | 3.10.20 |
| venv | `/root/venv` (активировать: `source /root/venv/bin/activate`) |
| Зависимости | зафиксированы в `requirements.txt` |
| Ollama | systemd-сервис, API `127.0.0.1:11434`, модель `mistral:latest` |

### Опционально: локальный запуск на MacBook (позже)

Если понадобится перенос на M1/M2 без сервера:

- использовать готовый Chroma-индекс или subset датасета;
- держать `TOP_K=3–5`, batch size 16–64;
- те же 7B/8B модели через Ollama.

## 3. Рекомендуемый MVP-Стек

| Компонент | Выбор для MVP | Почему |
| --- | --- | --- |
| Язык | Python 3.11+ | Хорошая совместимость с ML/RAG-инструментами |
| LLM | Ollama + `mistral` или `llama3.1:8b` | Локальный запуск без API-ключей |
| Embeddings | `sentence-transformers` или Ollama embeddings | Быстрый локальный старт |
| RAG-фреймворк | LlamaIndex | Удобный ingestion, indexing и query engine |
| Векторная БД | Chroma | Простая файловая persistent-БД |
| UI | Streamlit | Быстрый веб-интерфейс для прототипа |
| Данные | CSV/JSONL + Polars | 3M отзывов в raw; обработка через Polars |
| Конфигурация | `.env` + YAML/TOML | Удобно менять модели и пути |

## 4. Уровни Реализации

### Baseline: Минимально Рабочий Прототип

Сделать простой локальный RAG без сложной оптимизации:

- Один небольшой датасет.
- Один Chroma index.
- Один prompt-шаблон.
- Один Streamlit экран.
- Ручная проверка качества на нескольких запросах.

Цель Baseline: доказать, что идея работает end-to-end.

### Good: Удобный Локальный MVP

Улучшить качество и удобство:

- Добавить фильтры по жанру, рейтингу и автору.
- Показывать источники и найденные отзывы.
- Добавить логирование запросов.
- Сравнить несколько локальных LLM.
- Сравнить несколько embedding-моделей.
- Добавить небольшой eval-набор запросов.

Цель Good: получить приложение, которым реально удобно пользоваться локально.

### Production-Ready: Зрелая Версия

Подготовить архитектуру к надежной эксплуатации:

- Вынести RAG-логику в backend.
- Добавить FastAPI и Docker.
- Добавить автоматические тесты.
- Вести версии датасетов, prompt-шаблонов и моделей.
- Добавить мониторинг latency, ошибок и качества ответов.
- Добавить regression-evaluation для новых изменений.

Цель Production-ready: сделать систему поддерживаемой, тестируемой и расширяемой.

## 5. Архитектура MVP

```mermaid
flowchart TD
    User[User] --> StreamlitApp[Streamlit App]
    StreamlitApp --> QueryEngine[Query Engine]
    QueryEngine --> Retriever[Retriever]
    Retriever --> ChromaDB[Chroma Local DB]
    ChromaDB --> Reviews[Book Reviews]
    QueryEngine --> OllamaLLM[Ollama LLM]
    OllamaLLM --> Recommendation[Personalized Recommendation]
    Recommendation --> StreamlitApp
```

### Поток данных

1. Датасет с книгами и отзывами сохраняется в `data/raw/`.
2. Скрипт подготовки данных очищает и нормализует поля.
3. Подготовленные данные сохраняются в `data/processed/`.
4. Скрипт индексации разбивает отзывы на документы и создает embeddings.
5. Chroma сохраняет индекс в `storage/chroma/`.
6. Streamlit принимает запрос пользователя.
7. Retriever достает топ-K релевантных фрагментов.
8. LLM получает вопрос, контекст и генерирует рекомендацию.

## 6. Предлагаемая Структура Проекта

```text
ai_book_club/
├── README.md
├── PLAN.md
├── .env.example
├── requirements.txt
├── data/
│   ├── Books_rating.csv      # ~3M отзывов (Amazon Reviews)
│   ├── books_data.csv        # ~212k книг (Google Books metadata)
│   ├── raw/                  # опционально: копии исходников
│   └── processed/            # books_reviews.jsonl после prepare_data
├── src/
│   ├── notebooks/
│   │   └── EDA.ipynb         # первичный анализ (Polars)
│   └── ai_book_club/
│       ├── __init__.py
│       ├── config.py
│       ├── data_loader.py
│       ├── indexing.py
│       ├── rag.py
│       └── prompts.py
├── scripts/
│   ├── prepare_data.py
│   └── build_index.py
├── app/
│   └── streamlit_app.py
├── storage/
│   └── chroma/
└── tests/
```

## 7. Этапы Реализации

### Этап 0: Подготовка Окружения

Цель: подготовить локальную среду разработки.

Задачи:

- [x] Установить Python 3.10+ (на сервере: **3.10.20**).
- [x] Создать виртуальное окружение (`/root/venv`).
- [x] Установить Ollama (systemd, CPU-only mode).
- [x] Скачать локальную модель: `mistral:latest` (7.2B, Q4_K_M).
- [x] Проверить inference — `src/notebooks/mistral.ipynb`, `ollama list`.
- [x] Создать `requirements.txt` с зафиксированными версиями.
- [x] Добавить `.env.example` с базовыми переменными.
- [x] Проверить запуск Python/ноутбуков в venv.

Команды (текущая среда):

```bash
source /root/venv/bin/activate
pip install -r requirements.txt
ollama list
ollama run mistral
jupyter lab  # или notebook в src/notebooks/
```

Установленные зависимости — см. `requirements.txt`. **Ещё не установлено** (этапы 2–3):

```text
llama-index
llama-index-llms-ollama
llama-index-vector-stores-chroma
sentence-transformers
```

Пример будущего `.env.example`:

```bash
OLLAMA_MODEL=mistral
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
CHROMA_PERSIST_DIR=storage/chroma
CHROMA_COLLECTION_NAME=book_reviews
PROCESSED_DATA_PATH=data/processed/books_reviews.jsonl
DATA_SAMPLE_SIZE=50000
TOP_K=5
INDEX_BATCH_SIZE=128
```

Рекомендуемые значения для dev-сервера (6 CPU, 11 GB RAM, без GPU):

- `TOP_K=5` (для отладки можно `TOP_K=3`).
- `DATA_SAMPLE_SIZE=50000` для Baseline; `0` или omit — полный датасет на scale-up.
- Chunk size: 512–1024 токена (большинство отзывов короткие — начать с **1 отзыв = 1 document**).
- `INDEX_BATCH_SIZE=128`; при нехватке RAM снизить до 64.
- Первая LLM: `mistral`; если медленно — `llama3.1:8b` или меньшая модель.
- Embeddings: `all-MiniLM-L6-v2` для Baseline; для русских запросов на этапе Good — `intfloat/multilingual-e5-small`.

### Этап 1: Данные

Цель: подготовить датасет с книгами, описаниями и отзывами для индексации.

**Текущее состояние:**

- [x] Найти открытый датасет — Amazon Reviews (`Books_rating.csv`, ~3M отзывов) + Google Books (`books_data.csv`, ~212k книг).
- [x] Первичный EDA в `src/notebooks/EDA.ipynb` (Polars).
- [x] Проверка Ollama + `mistral` в `src/notebooks/mistral.ipynb`.
- [x] Перенести пути в `EDA.ipynb` на относительные.
- [x] EDA: join reviews ↔ books и match rate (~99.99%; unmatched = null Title).

**Исходные поля (до нормализации):**

| Файл | Ключевые колонки |
| --- | --- |
| `Books_rating.csv` | `Title`, `review/text`, `review/score`, `review/summary` |
| `books_data.csv` | `Title`, `description`, `authors`, `categories`, `ratingsCount` |

Join reviews ↔ books по `Title` (нужна нормализация: lowercase, strip; логировать % unmatched).

Минимальная схема данных (после `prepare_data.py`):

| Поле | Описание |
| --- | --- |
| `book_id` | Уникальный ID книги |
| `title` | Название книги |
| `authors` | Автор или список авторов |
| `description` | Описание книги |
| `categories` | Жанры или категории |
| `review_text` | Текст отзыва |
| `rating` | Оценка пользователя |
| `source` | Источник данных |

Задачи:

- [x] Написать скрипт `scripts/prepare_data.py` (Polars, streaming где возможно).
- [x] Join отзывов с метаданными книг по нормализованному `title`.
- [x] Удалить пустые и слишком короткие отзывы (например, `< 50` символов).
- [x] Нормализовать названия колонок под целевую схему.
- [x] Для Baseline: sample `DATA_SAMPLE_SIZE` (50k) с фильтрами; для scale-up — весь matched subset (`DATA_SAMPLE_SIZE=0`).
- [x] Сохранить результат в `data/processed/books_reviews.jsonl`.
- [x] Зафиксировать статистику: matched/unmatched, null descriptions, распределение рейтингов.

### Этап 2: Индексация В Chroma

Цель: построить локальный векторный индекс для поиска релевантных отзывов.

Задачи:

- [x] Настроить embedding-модель (`all-MiniLM-L6-v2`).
- [x] Преобразовать строки датасета в документы (1 отзыв = 1 document; chromadb + sentence-transformers).
- [x] Добавить metadata: `title`, `authors`, `rating`, `categories`, `source`.
- [x] Chunking: не требуется на Baseline (короткие отзывы; 1 doc = 1 review).
- [x] Создать persistent Chroma collection (HNSW, cosine).
- [x] Написать `src/python/build_index.py` (+ эксперимент в `src/notebooks/build_index.ipynb`).
- [x] Проверить, что индекс сохраняется в `storage/chroma/`.
- [x] Добавить простой smoke-test retrieval-запроса.

### Этап 3: RAG-Пайплайн

Цель: связать пользовательский запрос, retrieval и генерацию ответа.

Задачи:

- [x] Создать модуль `src/python/rag.py`.
- [x] Реализовать загрузку Chroma index.
- [x] Настроить top-K retrieval.
- [x] Подготовить prompt-шаблон для книжной рекомендации.
- [x] Передавать в LLM только релевантные отзывы и metadata.
- [x] Возвращать структурированный ответ: рекомендация, причины, источники.
- [x] Добавить обработку случая, когда релевантных отзывов мало.

Желаемый формат ответа:

```text
Рекомендация: <название книги>

Почему подходит:
- <причина 1>
- <причина 2>
- <причина 3>

На основе отзывов:
- <краткая выдержка или summary>

Ограничения:
- <что система не смогла уверенно подтвердить>
```

### Этап 4: Streamlit-Интерфейс

Цель: сделать простой веб-интерфейс для общения с помощником.

Задачи:

- [ ] Создать `app/streamlit_app.py`.
- [ ] Добавить поле для пользовательского запроса.
- [ ] Добавить настройки: модель, top-K, фильтр по жанру.
- [ ] Показывать сгенерированную рекомендацию.
- [ ] Показывать найденные источники и отзывы.
- [ ] Добавить индикатор загрузки.
- [ ] Добавить понятные ошибки, если Ollama или Chroma недоступны.

Команда запуска:

```bash
streamlit run app/streamlit_app.py
```

### Этап 5: Оценка Качества

Цель: понять, насколько хорошо система рекомендует книги.

Задачи:

- [ ] Создать набор тестовых пользовательских запросов.
- [ ] Проверять, что retrieval возвращает тематически релевантные отзывы.
- [ ] Проверять, что ответ не выдумывает книги вне контекста.
- [ ] Логировать запрос, retrieved documents и итоговый ответ.
- [ ] Добавить ручную оценку качества: relevance, usefulness, groundedness.
- [ ] Сравнить несколько моделей Ollama.

Минимальные метрики:

- Retrieval relevance.
- Answer groundedness.
- Latency.
- User usefulness score.

### Этап 6: Улучшения После MVP

Цель: улучшить качество поиска и рекомендаций после первого работающего прототипа.

Идеи:

- [ ] Metadata-фильтры по жанру, рейтингу и автору.
- [ ] Hybrid search: BM25 + vector search.
- [ ] Reranking retrieved-документов.
- [ ] Отдельные embeddings для описаний книг и отзывов.
- [ ] Кэширование популярных запросов.
- [ ] История пользовательских предпочтений.
- [ ] Экспорт рекомендаций в Markdown.
- [ ] Сравнение двух книг по отзывам.
- [ ] Summary плюсов и минусов книги.

## 8. Production-Ready Направление

Это не требуется для MVP, но полезно держать как дальнейшую дорожную карту.

### Backend

- [ ] Вынести RAG-логику в FastAPI.
- [ ] Добавить REST API: `/recommend`, `/health`, `/sources`.
- [ ] Добавить Dockerfile.
- [ ] Добавить docker-compose для приложения и локального хранилища.
- [ ] Добавить structured logging.

### MLOps И Наблюдаемость

- [ ] Логировать версии моделей, embeddings и датасетов.
- [ ] Добавить MLflow для экспериментов с моделями и prompt-шаблонами.
- [ ] Добавить Evidently AI для анализа качества данных.
- [ ] Добавить базовый monitoring latency и ошибок.
- [ ] Добавить regression-набор запросов для проверки качества.

### Качество И Безопасность

- [ ] Добавить unit-тесты для data loading и config.
- [ ] Добавить integration-тест RAG-пайплайна на маленьком фикстурном датасете.
- [ ] Проверять, что ответы основаны на retrieved-контексте.
- [ ] Не хранить API-ключи и приватные данные в репозитории.
- [ ] Добавить ограничения на размер пользовательского запроса.

## 9. Основной Трекер Задач

### MVP

- [ ] Создать структуру проекта (`scripts/`, `src/ai_book_club/`, `app/`, `storage/`).
- [x] Создать `requirements.txt`.
- [x] Создать `.env.example`.
- [x] Установить и проверить Ollama + `mistral`.
- [x] Настроить venv и зависимости (`/root/venv`).
- [x] Получить датасет книг и отзывов (`data/Books_rating.csv`, `data/books_data.csv`).
- [x] Подготовить processed subset для Baseline (50k отзывов).
- [x] Реализовать подготовку данных (`src/python/prepare_data.py`).
- [x] Реализовать построение Chroma index (`src/python/build_index.py`).
- [x] Реализовать RAG query engine (`src/python/rag.py`).
- [x] Реализовать prompt для рекомендации книг.
- [ ] Создать Streamlit UI.
- [ ] Выполнить ручной end-to-end тест.
- [ ] Обновить `README.md` инструкциями запуска.

### Улучшенная Версия

- [ ] Добавить фильтры по жанрам и рейтингу.
- [ ] Добавить отображение источников.
- [ ] Добавить логирование запросов и ответов.
- [ ] Добавить набор eval-запросов.
- [ ] Сравнить минимум две LLM-модели.
- [ ] Сравнить минимум две embedding-модели.
- [ ] Улучшить prompt на основе ошибок MVP.

### Production-Ready Версия

- [ ] Вынести бизнес-логику из Streamlit в отдельный backend.
- [ ] Добавить FastAPI.
- [ ] Добавить Docker.
- [ ] Добавить автоматические тесты.
- [ ] Добавить MLflow для экспериментов.
- [ ] Добавить monitoring качества и latency.
- [ ] Подготовить demo-документацию.

## 10. Риски И Решения

| Риск | Симптом | Решение |
| --- | --- | --- |
| Медленная LLM на CPU | Ответ генерируется >30 сек | 7B/8B quantized, уменьшить top-K, сократить prompt |
| Плохой retrieval | Рекомендации не соответствуют вопросу | Улучшить chunking, metadata, embeddings, добавить reranking |
| Галлюцинации | LLM выдумывает книги или факты | Требовать ответ только на основе контекста, показывать источники |
| Join по Title | Много unmatched отзывов | Нормализация title, лог match rate, fallback только на review metadata |
| Грязные данные | Много нерелевантных отзывов | Фильтровать короткие, пустые и дубликаты |
| Большой индекс (3M) | Индексация часами, медленный retrieval | Baseline на 50k, scale-up поэтапно с замером latency |
| Русские запросы | Плохой retrieval на RU | Multilingual embeddings на этапе Good |
| Сложность стека | Трудно отлаживать | Сначала retrieval без LLM, потом generation, потом UI |

## 11. Рекомендуемый Порядок Работы

1. ~~Поднять окружение на сервере и проверить Ollama.~~ ✅
2. ~~Завершить EDA и зафиксировать match rate join reviews ↔ books.~~ ✅ (~99.99% match; usable ≥50 chars: ~2.99M)
3. ~~Реализовать `prepare_data.py` → subset 50k для Baseline.~~ ✅ (`data/processed/books_reviews.jsonl`)
4. ~~Построить Chroma index (`build_index.py`).~~ ✅ (`src/python/build_index.py`, `storage/chroma/`)
5. ~~Проверить retrieval без LLM (smoke-test запросы).~~ ✅
6. ~~Подключить LLM и prompt.~~ ✅ (`src/python/rag.py`, Chroma top-K + Ollama grounded answer)
7. Сделать Streamlit UI.
8. Провести ручной eval на 10–20 запросах.
9. Масштабировать датасет и улучшать retrieval/prompt по ошибкам.

## 12. Критерии Готовности MVP

MVP считается готовым, если:

- Пользователь может открыть Streamlit-приложение на сервере (или через port-forward).
- Можно ввести вопрос о книге на русском или английском.
- Система находит релевантные отзывы в Chroma.
- LLM генерирует рекомендацию на основе найденного контекста.
- Ответ содержит название книги, аргументацию и источники.
- Есть базовая инструкция запуска в `README.md`.
- Есть хотя бы 10 тестовых запросов для ручной проверки качества.

