# 🦙 RAG Ollama Chatbot - Fully Offline & Privacy-First

A production-ready Retrieval-Augmented Generation (RAG) chatbot built with Ollama, LangChain, and ChromaDB. **100% offline** - no API keys required, complete data privacy.

![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

## ✨ Features

### Core Functionality
- **Fully Offline RAG**: Chat with your documents using local LLMs (Ollama)
- **Multiple Document Formats**: Support for PDF, TXT, and Markdown files
- **Smart Document Processing**: Automatic chunking with optimal overlap for semantic retrieval
- **Vector Database**: ChromaDB for efficient similarity search
- **Local Embeddings**: Uses `nomic-embed-text` for document embeddings

### Advanced Features
- **Content-Based Deduplication**: SHA256 hashing prevents duplicate document indexing
- **Document Management**: Preview, delete, and manage indexed files through UI
- **Persistent Chat History**: SQLite-powered chat sessions with archive/restore functionality
- **Privacy-Focused Web Search**: Optional DuckDuckGo integration for hybrid retrieval
- **Toggleable Performance Options**: Control duplicate checking and web search based on needs
- **Real-time Statistics**: Track indexed documents, chunks, and chat history

### Technical Highlights
- Zero-cost operation (no paid APIs)
- Modular architecture with separation of concerns
- Lazy initialization for efficient resource management
- Normalized database schema with foreign key constraints
- Clean, distraction-free UI

## 📋 Prerequisites

- Python 3.8 or higher
- [Ollama](https://ollama.ai/) installed and running

## 🚀 Installation

### 1. Install Ollama Models

```bash
# Install LLM model (choose one based on your hardware)
ollama pull gemma3:12b    # Recommended for better quality
# or
ollama pull gemma3:4b     # Lighter, faster option

# Install embedding model
ollama pull nomic-embed-text
```

### 2. Clone the Repository

```bash
git clone https://github.com/yourusername/rag-ollama-project.git
cd rag-ollama-project
```

### 3. Install Python Dependencies

```bash
# Create virtual environment (recommended)
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 4. Start Ollama Server

```bash
ollama serve
```

## 💻 Usage

### Run the Application

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

### Upload and Process Documents

1. **Upload Files**: Click "Upload documents" in the sidebar
2. **Process**: Click the "📤 Process" button
3. **Batch Scan**: Or use "📂 Scan Folder" to process all files in `/documents`

### Chat with Your Documents

Simply type your question in the chat input and get answers based on your indexed documents!

### Document Management

- **Preview**: Click the 👁️ icon to view file details and sample chunks
- **Delete**: Click the 🗑️ icon to remove files from the database
- **Statistics**: View total indexed chunks in the sidebar

### Chat History

- **Auto-save**: Every conversation is automatically saved
- **Archive**: Save current chat and start fresh
- **Restore**: Load previous conversations from archive

## 📁 Project Structure

```
rag-ollama-project/
├── src/
│   ├── chatbot.py           # RAG chatbot with LangChain
│   ├── vector_store.py      # ChromaDB wrapper with CRUD operations
│   ├── retriever.py         # Document retrieval logic
│   ├── ingestion.py         # Document ingestion pipeline
│   ├── document_loader.py   # Multi-format document loader
│   ├── chunker.py          # Text chunking with overlap
│   ├── web_search.py       # Privacy-focused web search
│   ├── chat_history_db.py  # SQLite chat history manager
│   ├── embeddings.py       # Ollama embeddings wrapper
│   └── config.py           # Configuration settings
├── app.py                  # Streamlit web interface
├── requirements.txt        # Python dependencies
├── documents/              # Place your documents here
└── data/                   # Database storage (auto-created)
```

## ⚙️ Configuration

Edit `src/config.py` to customize settings:

```python
class Config:
    # Models
    LLM_MODEL = "gemma3:12b"           # Change model here
    EMBEDDING_MODEL = "nomic-embed-text"

    # Document Processing
    CHUNK_SIZE = 1000                   # Characters per chunk
    CHUNK_OVERLAP = 200                 # Overlap for context

    # Retrieval
    TOP_K_RESULTS = 4                   # Number of chunks to retrieve

    # LLM Settings
    TEMPERATURE = 0                     # 0 = deterministic, 1 = creative
```

## 🔧 How It Works

### RAG Pipeline

1. **Document Ingestion**
   - Load PDF/TXT/MD files
   - Compute SHA256 hash for deduplication
   - Split into chunks with overlap
   - Generate embeddings using Ollama
   - Store in ChromaDB vector database

2. **Query Processing**
   - User asks a question
   - Question is embedded using same model
   - Top-K similar chunks retrieved from ChromaDB
   - (Optional) Web search for additional context

3. **Response Generation**
   - Retrieved context + question sent to LLM
   - LLM generates answer based on context
   - Sources displayed for transparency

### Database Schema

**Sessions Table:**
- `id`, `name`, `created_at`, `updated_at`, `is_current`, `message_count`

**Messages Table:**
- `id`, `session_id`, `role`, `content`, `sources`, `created_at`

## 🌐 Advanced Features

### Web Search Integration

Enable in settings to augment answers with internet information:
- Uses DuckDuckGo for privacy
- Optional SearXNG support for fully self-hosted search
- Results clearly marked as "from the web"

### Content-Based Deduplication

- Files compared by content (SHA256), not filename
- Prevents wasted storage and redundant indexing
- Toggle on/off based on upload scenario

## 💡 Performance Tips

- **Model Selection**: `gemma3:4b` is faster, `gemma3:12b` gives better answers
- **Chunk Size**: Smaller chunks (500-1000) for precise retrieval, larger (1000-2000) for more context
- **Top K**: Increase for more comprehensive answers, decrease for faster responses
- **Skip Duplicates**: Disable for faster uploads when you know files are unique

## 🔍 Alternative Models

```bash
# Smaller/faster models
ollama pull gemma3:4b
ollama pull phi3:mini

# Larger/better models
ollama pull llama3.1:8b
ollama pull mistral:7b

# Alternative embeddings
ollama pull mxbai-embed-large
```

## ❗ Troubleshooting

### "Connection Error" or "Model Not Found"
- Ensure Ollama is running: `ollama serve`
- Verify models are installed: `ollama list`
- Pull missing models: `ollama pull gemma3:12b`

### Slow Response Times
- Use smaller model (`gemma3:4b`)
- Reduce `TOP_K_RESULTS` in config
- Disable web search if not needed
- Ensure sufficient RAM (8GB+ recommended)

### Documents Not Indexing
- Check file format (PDF, TXT, MD only)
- Verify Ollama embedding model is running
- Check console for error messages
- Disable duplicate checking temporarily

## 🛠️ Technology Stack

- **LLM Framework**: LangChain
- **Local LLM**: Ollama (Gemma 3)
- **Vector Database**: ChromaDB
- **Web Framework**: Streamlit
- **Chat History**: SQLite
- **Document Processing**: PyPDF, LangChain TextSplitter
- **Web Search**: BeautifulSoup4, Requests

## 🗺️ Roadmap

- [ ] Support for more file formats (DOCX, CSV, JSON)
- [ ] Multi-language support
- [ ] Chat history full-text search
- [ ] Export conversations to PDF/Markdown
- [ ] Conversation analytics and insights
- [ ] Custom system prompts
- [ ] Model switching from UI
- [ ] Dark mode theme

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- [Ollama](https://ollama.ai/) for providing local LLM runtime
- [LangChain](https://langchain.com/) for RAG framework
- [ChromaDB](https://www.trychroma.com/) for vector database
- [Streamlit](https://streamlit.io/) for rapid UI development

## 🔒 Privacy & Security

- **100% Offline**: No data leaves your machine (except optional web search)
- **No Telemetry**: No tracking or analytics
- **No API Keys**: No third-party services required
- **Local Storage**: All data stored in local SQLite and ChromaDB

## 💬 Support

If you find this project helpful, please give it a ⭐ on GitHub!

For issues or questions, please open an issue on the GitHub repository.

---

**Built with ❤️ for privacy-conscious developers**
