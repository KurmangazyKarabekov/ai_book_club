"""Streamlit UI for local RAG book recommendations."""

from __future__ import annotations

import sys
import uuid
from pathlib import Path

import streamlit as st
from ollama import Client

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rag import get_collection, recommend  

st.set_page_config(page_title="AI Book Club", page_icon="📚")
st.title("📚 AI Book Club")
st.caption("Local RAG recommendations: Chroma reviews + Ollama")
st.divider()

AVAILABLE_MODELS = ["mistral:latest", "qwen3.5:latest"]
DEFAULT_TOP_K = 3

_ollama = Client()


@st.cache_resource(show_spinner="Loading review index…")
def load_collection():
    return get_collection()


def _model_name(entry) -> str | None:
    return entry.model or entry.name


def unload_model(model: str) -> None:
    """Unload a model from Ollama VRAM/RAM (keep_alive=0)."""
    if not model:
        return
    try:
        _ollama.generate(model=model, prompt=".", keep_alive=0)
    except Exception:
        pass


def unload_other_models(keep: str) -> None:
    """Unload every loaded model except the one we are about to use."""
    try:
        for loaded in _ollama.ps().models:
            name = _model_name(loaded)
            if name and name != keep:
                unload_model(name)
    except Exception:
        pass


def handle_model_change() -> None:
    previous = st.session_state.get("active_ollama_model")
    current = st.session_state.model_select
    if previous and previous != current:
        unload_model(previous)
        unload_other_models(current)
    st.session_state.active_ollama_model = current


def _new_chat_messages() -> list[dict]:
    return []


def _init_state() -> None:
    if "chats" not in st.session_state:
        chat_id = uuid.uuid4().hex[:8]
        st.session_state.chats = {
            chat_id: {
                "title": "New chat",
                "messages": _new_chat_messages(),
            }
        }
        st.session_state.active_chat_id = chat_id

    if "model_select" not in st.session_state:
        st.session_state.model_select = AVAILABLE_MODELS[0]
    if "active_ollama_model" not in st.session_state:
        st.session_state.active_ollama_model = st.session_state.model_select


def create_new_chat() -> None:
    chat_id = uuid.uuid4().hex[:8]
    st.session_state.chats[chat_id] = {
        "title": "New chat",
        "messages": _new_chat_messages(),
    }
    st.session_state.active_chat_id = chat_id


def switch_chat(chat_id: str) -> None:
    st.session_state.active_chat_id = chat_id


def delete_chat(chat_id: str) -> None:
    if len(st.session_state.chats) == 1:
        st.session_state.chats[chat_id] = {
            "title": "New chat",
            "messages": _new_chat_messages(),
        }
        return

    del st.session_state.chats[chat_id]
    if st.session_state.active_chat_id == chat_id:
        st.session_state.active_chat_id = next(iter(st.session_state.chats))


def render_sources(sources: list[dict]) -> None:
    if not sources:
        st.caption("No sources retrieved.")
        return
    st.markdown("**Sources**")
    for i, src in enumerate(sources, 1):
        title = src.get("title") or "Untitled"
        rating = src.get("rating")
        dist = src.get("distance")
        dist_str = f"{dist:.4f}" if isinstance(dist, (int, float)) else dist
        label = f"#{i} · {title} · rating={rating} · dist={dist_str}"
        with st.expander(label):
            authors = src.get("authors")
            categories = src.get("categories")
            if authors:
                st.caption(f"Authors: {authors}")
            if categories:
                st.caption(f"Categories: {categories}")
            snippet = (src.get("text") or "")[:200]
            st.write(snippet + ("…" if len(src.get("text") or "") > 200 else ""))


_init_state()
active_chat = st.session_state.chats[st.session_state.active_chat_id]

with st.sidebar:
    st.header("Chats")
    st.button("New chat", on_click=create_new_chat, use_container_width=True, type="primary")
    st.divider()

    for chat_id, chat_data in st.session_state.chats.items():
        label = chat_data["title"]
        is_active = chat_id == st.session_state.active_chat_id
        cols = st.columns([4, 1])
        if cols[0].button(
            label,
            key=f"chat_{chat_id}",
            use_container_width=True,
            type="primary" if is_active else "secondary",
        ):
            switch_chat(chat_id)
            st.rerun()
        if cols[1].button("×", key=f"del_{chat_id}", help="Delete chat"):
            delete_chat(chat_id)
            st.rerun()

    st.divider()
    st.header("Settings")
    model = st.selectbox(
        "Model",
        AVAILABLE_MODELS,
        key="model_select",
        on_change=handle_model_change,
    )
    top_k = st.slider("Top-K", min_value=1, max_value=10, value=DEFAULT_TOP_K)
    st.caption(f"Model: `{model}` · Local RAG (Chroma + Ollama)")

    try:
        loaded = [_model_name(m) for m in _ollama.ps().models if _model_name(m)]
        if loaded:
            st.caption(f"In memory: {', '.join(f'`{m}`' for m in loaded)}")
    except Exception:
        st.caption("Ollama status unavailable")

if not active_chat["messages"]:
    st.info("Ask for a book recommendation — answers are grounded in retrieved reviews.")

for msg in active_chat["messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Ask me about books..."):
    unload_other_models(model)

    if active_chat["title"] == "New chat":
        active_chat["title"] = prompt[:40] + ("…" if len(prompt) > 40 else "")

    active_chat["messages"].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            collection = load_collection()
        except FileNotFoundError as exc:
            st.error(
                f"Chroma index not found. Build it with `build_index.py` first.\n\n{exc}"
            )
            answer = "Sorry — the review index is not available."
            active_chat["messages"].append({"role": "assistant", "content": answer})
        except Exception as exc:
            st.error(f"Failed to load Chroma collection: {exc}")
            answer = "Sorry — could not load the review index."
            active_chat["messages"].append({"role": "assistant", "content": answer})
        else:
            try:
                with st.spinner("Searching reviews and generating…"):
                    result = recommend(
                        prompt,
                        collection=collection,
                        top_k=top_k,
                        ollama_model=model,
                    )
                answer = result.get("answer") or ""
                st.markdown(answer)
                render_sources(result.get("sources") or [])
                active_chat["messages"].append({"role": "assistant", "content": answer})
            except Exception as exc:
                st.error(
                    "Ollama request failed. Is the Ollama service running and "
                    f"is model `{model}` available?\n\n{exc}"
                )
                answer = "Sorry — the language model is not available right now."
                active_chat["messages"].append({"role": "assistant", "content": answer})
