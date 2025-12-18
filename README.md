# Marketing Research AI Agent 

A sophisticated AI-powered agent for marketing research that combines local knowledge base (ChromaDB) with real-time web search (Tavily) to answer questions about Meta Ads vs Google Ads budgeting and marketing strategies.

## 🎯 Features

- **Hybrid RAG System**: Combines local vector database with real-time web search
- **Smart Document Grading**: Uses LLM to assess relevance of retrieved documents
- **Adaptive Retrieval**: Falls back to web search when local knowledge is insufficient
- **Interactive UI**: Clean Streamlit interface with example questions
- **RESTful API**: FastAPI backend for easy integration

## 🛠️ Technology Stack

### Core Technologies
- **LLM**: Google Gemini 2.5 Flash (via LangChain)
- **Vector Database**: ChromaDB for persistent storage
- **Embeddings**: HuggingFace sentence-transformers (all-MiniLM-L6-v2)
- **Web Search**: Tavily Search API
- **Framework**: LangGraph for agent orchestration

### Backend & Frontend
- **API**: FastAPI with async support
- **UI**: Streamlit for interactive web interface
- **Rate Limiting**: Built-in rate limiter for API quota management

## 📋 Prerequisites

- Python 3.8+
- Google Gemini API key (free tier available)
- Tavily API key (optional, for web search)

## 🚀 Installation

1. **Clone the repository**
```bash
git clone <repository-url>
cd zocket
```

2. **Create virtual environment**
```bash
python -m venv venv
venv\Scripts\activate  # On Windows
# source venv/bin/activate  # On Linux/Mac
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Set up environment variables**

Create a `.env` file in the project root:
```env
GOOGLE_API_KEY=your_gemini_api_key_here
TAVILY_API_KEY=your_tavily_api_key_here  # Optional
```

To get API keys:
- **Google Gemini**: https://makersuite.google.com/app/apikey
- **Tavily**: https://tavily.com/ (optional, for web search)

## 📁 Project Structure

```
zocket/
├── agent.py              # LangGraph agent with RAG pipeline
├── main.py               # FastAPI backend server
├── streamlit_app.py      # Streamlit UI
├── ingest.py             # Document ingestion script
├── requirements.txt      # Python dependencies
├── .env                  # API keys (create this)
├── data/                 # Place your .txt files here
│   └── *.txt            # Marketing research documents
└── chroma_db/           # Vector database (auto-created)
```

## 🎮 Usage

### Step 1: Ingest Documents

Place your marketing research documents (`.txt` files) in the `data/` folder, then run:

```bash
python ingest.py
```

This will:
- Load all `.txt` files from the `data/` folder
- Split them into chunks
- Create embeddings using HuggingFace
- Store in ChromaDB (`chroma_db/` folder)

### Step 2: Start the Backend API

```bash
python main.py
```

The API will start at `http://localhost:8000`

API Endpoints:
- `GET /` - Health check
- `POST /run-agent` - Submit questions
- `GET /docs` - Swagger UI documentation

### Step 3: Launch the Streamlit UI

In a new terminal (keep the backend running):

```bash
streamlit run streamlit_app.py
```

The UI will open at `http://localhost:8501`

## 💡 How It Works

### Agent Workflow

```
1. Retrieve → 2. Grade Documents → 3. Decision → 4. Generate
                                       ↓
                                  Web Search (if needed)
```

1. **Retrieve**: Fetches top 3 relevant documents from ChromaDB
2. **Grade Documents**: LLM assesses relevance of each document
3. **Decision**: 
   - If relevant docs found → Generate answer
   - If no relevant docs → Web search via Tavily
4. **Generate**: Creates final answer using retrieved context

### Key Components

- **Rate Limiting**: 0.08 requests/second to stay within free tier limits
- **Structured Output**: Pydantic models for reliable LLM responses
- **Error Handling**: Graceful fallbacks and retry mechanisms
- **Source Tracking**: Tracks whether answer came from ChromaDB, web, or both

## 📝 Example Questions

- "What is the average CPC for Meta Ads?"
- "How should I allocate budget between Meta and Google Ads?"
- "What are the best practices for testing ad campaigns?"
- "When should I use Meta Ads vs Google Ads?"

## 🔧 Configuration

### Adjust Retrieval Settings

In `agent.py`:
```python
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})  # Number of docs
```

### Modify Rate Limiting

In `agent.py`:
```python
rate_limiter = InMemoryRateLimiter(
    requests_per_second=0.08,  # Adjust based on your quota
    check_every_n_seconds=0.1,
    max_bucket_size=5,
)
```

### Change Chunk Size

In `ingest.py`:
```python
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,      # Adjust chunk size
    chunk_overlap=50,    # Adjust overlap
)
```

## 🐛 Troubleshooting

**Backend won't start:**
- Check if port 8000 is available
- Verify `.env` file exists with valid API keys

**Web search not working:**
- Ensure `TAVILY_API_KEY` is set in `.env`
- Check console for initialization messages

**Slow responses:**
- Normal due to rate limiting (free tier)
- Each request may take 10-15 seconds

**No documents retrieved:**
- Run `python ingest.py` first
- Check if `chroma_db/` folder exists
- Verify `.txt` files are in `data/` folder

## 📦 Dependencies

Key packages:
- `fastapi==0.115.5` - API framework
- `streamlit==1.39.0` - UI framework
- `langchain==0.3.9` - LLM framework
- `langchain-google-genai==2.0.5` - Gemini integration
- `langchain-chroma==0.1.4` - Vector database
- `langgraph==0.2.45` - Agent orchestration
- `chromadb==0.5.20` - Vector storage
- `sentence-transformers==3.3.1` - Embeddings

See `requirements.txt` for complete list.

## 🎓 Assignment Context

This project was developed  to demonstrate:
- RAG (Retrieval-Augmented Generation) implementation
- Agent-based architecture using LangGraph
- Integration of multiple AI tools and services
- Production-ready API design
- User-friendly interface development



---

**Note**: This project uses free tier APIs. Response times may be slower due to rate limiting.
