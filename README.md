<<<<<<< HEAD
# AI books recomendations

# How run

\`\`\`bash
streamlit run streamlit_chat.py --server.address 127.0.0.1 --server.port 8501
\`\`\`
По плану сейчас делаю 

Сейчас:     EDA join + match rate
join Books_rating.csv ↔ books_data.csv по Title
нормализация title (lowercase, strip)
посчитать match rate — сколько % отзывов нашли книгу
посмотреть null в description, categories
Без этого непонятно, насколько надёжен join.

Следом:     prepare_data.py → books_reviews.jsonl (50k)
фильтры: пустые/короткие отзывы (< 50 символов)
join + нормализация колонок
sample 50 000 отзывов для Baseline
выход: data/processed/books_reviews.jsonl
Целевая схема: book_id, title, authors, description, categories, review_text, rating, source.

Дальше:     build_index.py → Chroma
Потом:      rag.py (retrieval без LLM → с LLM)
Затем:      встроить RAG в streamlit_chat.py
В конце:    eval + README