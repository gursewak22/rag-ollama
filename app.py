"""
Streamlit web interface for Ollama RAG Chatbot.
Fully offline - no API keys needed!
"""

import streamlit as st
from pathlib import Path
import tempfile
import os

from src.chatbot import RAGChatbot, ChatResponse
from src.ingestion import IngestionPipeline
from src.vector_store import VectorStore
from src.config import config
from src.chat_history_db import ChatHistoryDB


# Page configuration
st.set_page_config(
    page_title="RAG Chatbot (Ollama)",
    page_icon="🦙",
    layout="wide",
)

# Hide Streamlit UI elements
st.markdown("""
    <style>
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        header {visibility: hidden;}
        .stDeployButton {display: none;}
        button[kind="header"] {display: none;}
        [data-testid="stToolbar"] {display: none;}
        [data-testid="stHeader"] {display: none;}
        [data-testid="stStatusWidget"] {display: none;}
    </style>
""", unsafe_allow_html=True)


def init_session_state():
    """Initialize session state variables."""
    if "chat_db" not in st.session_state:
        st.session_state.chat_db = ChatHistoryDB()

    if "messages" not in st.session_state:
        # Try to load previous session from database
        loaded_messages = st.session_state.chat_db.load_current_session()
        st.session_state.messages = loaded_messages if loaded_messages else []

    if "chatbot" not in st.session_state:
        st.session_state.chatbot = None
    if "pipeline" not in st.session_state:
        st.session_state.pipeline = IngestionPipeline()
    if "vector_store" not in st.session_state:
        st.session_state.vector_store = VectorStore()
    if "skip_duplicates" not in st.session_state:
        st.session_state.skip_duplicates = True
    if "enable_web_search" not in st.session_state:
        st.session_state.enable_web_search = False


def get_chatbot():
    """Get or create chatbot instance."""
    if st.session_state.chatbot is None or \
       st.session_state.chatbot.enable_web_search != st.session_state.enable_web_search:
        st.session_state.chatbot = RAGChatbot(enable_web_search=st.session_state.enable_web_search)
    return st.session_state.chatbot


def process_uploaded_files(uploaded_files, skip_duplicates=True):
    """Handle uploaded files."""
    for uploaded_file in uploaded_files:
        suffix = Path(uploaded_file.name).suffix
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            tmp_path = tmp_file.name

        try:
            result = st.session_state.pipeline.ingest_file(
                tmp_path,
                skip_duplicates=skip_duplicates,
                original_filename=uploaded_file.name
            )
            if result["status"] == "success":
                st.success(f"✓ {uploaded_file.name}: {result['chunks_created']} chunks")
            elif result["status"] == "skipped":
                st.warning(f"⚠️ {uploaded_file.name}: Already in database")
            else:
                st.error(f"✗ {uploaded_file.name}: {result.get('message', 'Error')}")
        except Exception as e:
            st.error(f"✗ {uploaded_file.name}: {str(e)}")
        finally:
            os.unlink(tmp_path)


def main():
    """Main application."""
    init_session_state()
    
    # Header
    st.title("🦙 RAG Chatbot")
    st.markdown("*Powered by Ollama - Fully Offline!*")
    
    # Sidebar
    with st.sidebar:
        st.header("📁 Document Management")
        
        # Model info
        st.info(f"""
        **Models:**
        - LLM: `{config.LLM_MODEL}`
        - Embeddings: `{config.EMBEDDING_MODEL}`
        
        Make sure Ollama is running!
        """)
        
        st.divider()

        # Duplicate checking toggle
        st.session_state.skip_duplicates = st.checkbox(
            "Skip duplicate files",
            value=st.session_state.skip_duplicates,
            help="Check existing files before adding to avoid duplicates. Disable for faster uploads if you know files are unique."
        )

        # File upload
        uploaded_files = st.file_uploader(
            "Upload documents",
            type=["pdf", "txt", "md"],
            accept_multiple_files=True,
        )

        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("📤 Process", use_container_width=True):
                if uploaded_files:
                    with st.spinner("Processing..."):
                        process_uploaded_files(uploaded_files, skip_duplicates=st.session_state.skip_duplicates)
                else:
                    st.warning("Upload files first!")

        with col2:
            if st.button("📂 Scan Folder", use_container_width=True):
                with st.spinner("Ingesting from /documents..."):
                    result = st.session_state.pipeline.ingest_directory(skip_duplicates=st.session_state.skip_duplicates)
                    if result["status"] == "success":
                        st.success(f"✓ {result['chunks_created']} chunks added")
                    elif result["status"] == "info":
                        st.info(result.get("message", "All documents already indexed"))
                    else:
                        st.warning(result.get("message", "No documents found"))
        
        st.divider()

        # Stats
        st.header("📊 Statistics")
        try:
            stats = st.session_state.vector_store.get_collection_stats()
            st.metric("Indexed Chunks", stats.get("count", 0))
        except:
            st.info("No documents indexed yet")

        st.divider()

        # Document management - List and remove files
        st.header("📋 Indexed Documents")
        try:
            sources = st.session_state.vector_store.get_all_sources()
            if sources:
                st.caption(f"{len(sources)} file(s) in database")

                for source in sources:
                    col1, col2, col3 = st.columns([3, 1, 1])
                    with col1:
                        st.text(Path(source).name)
                    with col2:
                        if st.button("👁️", key=f"preview_{source}", help=f"Preview {Path(source).name}"):
                            st.session_state[f"show_preview_{source}"] = not st.session_state.get(f"show_preview_{source}", False)
                    with col3:
                        if st.button("🗑️", key=f"del_{source}", help=f"Remove {Path(source).name}"):
                            with st.spinner(f"Removing {Path(source).name}..."):
                                try:
                                    deleted_count = st.session_state.vector_store.delete_by_source(source)
                                    st.success(f"Removed {deleted_count} chunks from {Path(source).name}")
                                    st.rerun()
                                except Exception as e:
                                    st.error(f"Error removing file: {str(e)}")

                    # Show preview if toggled
                    if st.session_state.get(f"show_preview_{source}", False):
                        with st.expander(f"📄 {Path(source).name} - Details", expanded=True):
                            info = st.session_state.vector_store.get_source_info(source)

                            # Show file info
                            col_info1, col_info2 = st.columns(2)
                            with col_info1:
                                st.metric("Total Chunks", info.get("total_chunks", 0))
                            with col_info2:
                                st.caption(f"Hash: {info.get('file_hash', 'N/A')[:16]}...")

                            st.divider()

                            # Show sample chunks
                            st.subheader("Sample Chunks (first 3)")
                            docs = st.session_state.vector_store.get_documents_by_source(source, limit=3)

                            if docs:
                                for i, doc in enumerate(docs, 1):
                                    st.markdown(f"**Chunk {i}:**")
                                    content = doc["content"]
                                    # Truncate if too long
                                    if len(content) > 500:
                                        content = content[:500] + "..."
                                    st.text_area(
                                        f"Content {i}",
                                        content,
                                        height=150,
                                        key=f"preview_content_{source}_{i}",
                                        label_visibility="collapsed"
                                    )
                            else:
                                st.info("No chunks found")
            else:
                st.info("No documents indexed yet")
        except Exception as e:
            st.error(f"Error loading documents: {str(e)}")
        
        st.divider()

        # Chat History Management
        st.header("💬 Chat History")

        # Show statistics
        stats = st.session_state.chat_db.get_statistics()
        if stats:
            col_stat1, col_stat2 = st.columns(2)
            with col_stat1:
                st.caption(f"💬 {stats.get('current_messages', 0)} messages")
            with col_stat2:
                st.caption(f"📚 {stats.get('archived_sessions', 0)} archived")

        st.divider()

        # Archive current chat
        if st.button("📂 Archive Current Chat", use_container_width=True, help="Archive and start new chat"):
            if st.session_state.messages:
                if st.session_state.chat_db.archive_current_session():
                    st.session_state.messages = []
                    st.success("Chat archived! Starting new chat.")
                    st.rerun()
            else:
                st.info("No messages to archive")

        # Archived sessions dropdown
        archived = st.session_state.chat_db.list_archived_sessions()
        if archived:
            st.caption(f"Load archived conversation:")

            selected_archive = st.selectbox(
                "Select chat",
                options=[None] + archived,
                format_func=lambda x: "Select a chat..." if x is None else f"{x['name']} ({x['message_count']} msgs)",
                key="archive_selector",
                label_visibility="collapsed"
            )

            if selected_archive:
                col_load_btn, col_del_btn = st.columns(2)

                with col_load_btn:
                    if st.button("📥 Load", use_container_width=True, key="load_archive"):
                        loaded = st.session_state.chat_db.load_archived_session(selected_archive["id"])
                        if loaded:
                            st.session_state.messages = loaded
                            st.session_state.chat_db.save_current_session(loaded)
                            st.success(f"Loaded {len(loaded)} messages!")
                            st.rerun()

                with col_del_btn:
                    if st.button("🗑️", use_container_width=True, key="delete_archive", help="Delete archive"):
                        if st.session_state.chat_db.delete_session(selected_archive["id"]):
                            st.success("Archive deleted!")
                            st.rerun()

        st.divider()

        if st.button("🗑️ Clear Current Chat", use_container_width=True):
            st.session_state.messages = []
            st.session_state.chat_db.clear_current_session()
            st.rerun()

        st.divider()

        # Settings
        st.header("⚙️ Settings")

        # Web search toggle
        st.session_state.enable_web_search = st.checkbox(
            "🌐 Enable Web Search",
            value=st.session_state.enable_web_search,
            help="Enhance answers with privacy-focused web search (DuckDuckGo). Requires internet connection."
        )

        if st.session_state.enable_web_search:
            st.info("Web search enabled - answers will include information from the internet")

        st.divider()

        st.caption(f"Chunk size: {config.CHUNK_SIZE}")
        st.caption(f"Top K results: {config.TOP_K_RESULTS}")
    
    # Chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                with st.expander("📚 Sources"):
                    for source in message["sources"]:
                        st.markdown(f"• {source}")
    
    # Chat input
    if prompt := st.chat_input("Ask a question about your documents..."):
        # Add user message
        st.session_state.messages.append({
            "role": "user",
            "content": prompt,
        })

        with st.chat_message("user"):
            st.markdown(prompt)

        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("Thinking... (this may take a moment with local models)"):
                try:
                    chatbot = get_chatbot()
                    response: ChatResponse = chatbot.simple_chat(prompt)

                    st.markdown(response.answer)

                    # Show sources
                    source_names = list(set(
                        doc.metadata.get("source", "Unknown")
                        for doc in response.sources
                    ))

                    if source_names:
                        with st.expander("📚 Sources"):
                            for source in source_names:
                                st.markdown(f"• {source}")

                    # Save to history
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": response.answer,
                        "sources": source_names,
                    })

                    # Auto-save chat history to database after each interaction
                    st.session_state.chat_db.save_current_session(st.session_state.messages)

                except Exception as e:
                    st.error(f"Error: {str(e)}")
                    st.info("Make sure Ollama is running: `ollama serve`")


if __name__ == "__main__":
    main()
