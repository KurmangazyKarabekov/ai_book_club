import uuid

import streamlit as st
from ollama import Client, chat

st.set_page_config(page_title="AI Book Club", page_icon="📚")
st.title("📚 AI Book Club")
st.caption("Personal book recommendations powered by local LLM + Ollama")
st.divider()

SYSTEM_PROMPT = "You are a book assistant. Recommend books clearly and briefly."
AVAILABLE_MODELS = ["mistral:latest", "qwen3.5:latest"]

_ollama = Client()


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
    return [{"role": "system", "content": SYSTEM_PROMPT}]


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
    temperature = st.slider("Creativity", 0.0, 1.0, 0.7)
    st.caption(f"Model: `{model}` · Running locally")

    try:
        loaded = [_model_name(m) for m in _ollama.ps().models if _model_name(m)]
        if loaded:
            st.caption(f"In memory: {', '.join(f'`{m}`' for m in loaded)}")
    except Exception:
        pass

if len(active_chat["messages"]) == 1:
    st.info("Start a new conversation — ask about genres, authors, or mood.")

for msg in active_chat["messages"]:
    if msg["role"] != "system":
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
        def stream_response():
            for chunk in chat(
                model=model,
                messages=active_chat["messages"],
                stream=True,
                options={"temperature": temperature},
            ):
                if chunk.message.content:
                    yield chunk.message.content

        answer = st.write_stream(stream_response)

    active_chat["messages"].append({"role": "assistant", "content": answer})
