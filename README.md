# RAG Q&A Support Bot

A complete Retrieval Augmented Generation (RAG) system that crawls websites, processes content, generates embeddings, and answers questions based on the crawled content.

## 🎯 Features

- **Web Crawling**: Automatically crawl and extract content from websites
- **Text Cleaning**: Remove HTML, normalize text, clean boilerplate
- **Smart Chunking**: Semantic-aware text chunking with overlap
- **Embeddings**: Using HuggingFace Sentence Transformers (all-MiniLM-L6-v2)
- **Vector Database**: Persistent storage with Chroma
- **LLM Integration**: OpenAI GPT-3.5-turbo for answer generation
- **REST API**: FastAPI endpoints for ingestion and querying
- **CLI Tools**: Command-line scripts for easy usage

## 📋 Architecture

```
┌──────────────────────────────────────────────────────┐
│                    RAG System Flow                     │
├──────────────────────────────────────────────────────┤
│ 1. CRAWLING        │ Fetch web pages                  │
│ 2. CLEANING        │ Remove noise, normalize           │
│ 3. CHUNKING        │ Split into semantic pieces        │
│ 4. EMBEDDINGS      │ Generate vector representations   │
│ 5. STORAGE         │ Store in Chroma vector DB         │
│ 6. RETRIEVAL       │ Find relevant docs for query      │
│ 7. GENERATION      │ LLM generates answer from context │
└──────────────────────────────────────────────────────┘
```

### 1. Setup

Clone the repository and install dependencies:

```bash
pip install -r requirements.txt
```

### 2. Configuration

Copy and configure the environment file:

```bash
cp .env.example .env
```

Edit `.env` and add your OpenAI API key:

```
OPENAI_API_KEY=your_openai_api_key_here
```

### 3. Ingest Data

Crawl and ingest a website:

```bash
# Single website
python scripts/ingest.py https://example.com

# Multiple websites
python scripts/ingest.py https://example.com https://another-site.com

# With options
python scripts/ingest.py https://example.com --max-pages 20 --chunk-method semantic
```

### 4. Query

Ask questions in different modes:

```bash
# Single question
python scripts/query.py "What is your refund policy?"

# Interactive mode
python scripts/query.py -i

# Batch mode
python scripts/query.py --batch questions.txt --output results.json
```

### 5. API Server

Start the FastAPI server:

```bash
python -m uvicorn src.app:app --reload --host 0.0.0.0 --port 8000
```

API will be available at `http://localhost:8000`

## 📚 API Endpoints

### Health Check
```
GET /api/health
```

### Ingest Documents
```
POST /api/ingest
{
  "urls": ["https://example.com"],
  "max_pages_per_domain": 10,
  "chunk_method": "semantic"
}
```

### Ask Question
```
POST /api/ask
{
  "question": "What is your refund policy?",
  "top_k": 3
}
```

Response:
```json
{
  "answer": "Your answer here...",
  "sources": [
    {
      "url": "https://example.com/page",
      "similarity": 0.95
    }
  ],
  "question": "What is your refund policy?",
  "context_used": true,
  "model": "gpt-3.5-turbo"
}
```

### Get Statistics
```
GET /api/stats
```

### Clear Database
```
POST /api/clear
```

## 📁 Project Structure

```
AIAssignment/
├── config/
│   └── settings.py           # Configuration management
├── src/
│   ├── app.py               # FastAPI application
│   ├── crawler.py           # Web crawler
│   ├── text_cleaner.py      # Text preprocessing
│   ├── chunker.py           # Text chunking
│   ├── embeddings.py        # Embedding generation
│   ├── vector_db.py         # Vector database management
│   ├── retriever.py         # Retrieval logic
│   ├── generator.py         # Answer generation
│   └── pipeline.py          # Orchestration
├── scripts/
│   ├── ingest.py            # Data ingestion CLI
│   └── query.py             # Query CLI
├── data/
│   └── chroma_db/           # Vector database storage
├── .env.example             # Environment template
├── requirements.txt         # Python dependencies
└── README.md               # This file
```

## ⚙️ Configuration

Edit `config/settings.py` or `.env` to customize:

| Setting | Default | Description |
|---------|---------|-------------|
| `OPENAI_API_KEY` | - | OpenAI API key (required) |
| `CHROMA_DB_PATH` | `./data/chroma_db` | Vector database location |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | HuggingFace model |
| `CHUNK_SIZE` | 512 | Characters per chunk |
| `CHUNK_OVERLAP` | 50 | Overlap between chunks |
| `RETRIEVAL_TOP_K` | 3 | Documents to retrieve |
| `SIMILARITY_THRESHOLD` | 0.5 | Minimum relevance score |
| `MAX_PAGES_PER_DOMAIN` | 10 | Pages to crawl per domain |

## 🔄 Workflow Example

### Step 1: Ingest Wikipedia's Python page

```bash
python scripts/ingest.py https://en.wikipedia.org/wiki/Python_(programming_language) --max-pages 5
```

Output:
```
Crawled pages: 5
Cleaned documents: 5
Chunks created: 42
Chunks embedded: 42
Chunks stored: 42
```

### Step 2: Ask a question

```bash
python scripts/query.py "What year was Python created?"
```

Output:
```
ANSWER
======
Python was created in 1989 by Guido van Rossum.

SOURCES
=======
1. https://en.wikipedia.org/wiki/Python_(programming_language)
   Relevance: 94%
```

## 🔍 How Each Component Works

### Crawler (`src/crawler.py`)
- Uses BeautifulSoup to parse HTML
- Extracts text while removing scripts/styles
- Follows links within the same domain
- Respects max pages limit

### Text Cleaner (`src/text_cleaner.py`)
- Removes HTML tags
- Normalizes whitespace
- Removes URLs and emails
- Filters short/duplicate lines

### Chunker (`src/chunker.py`)
- **Semantic**: Splits on paragraphs then sentences
- **Sentence**: Splits on sentence boundaries
- **Paragraph**: Splits on paragraph breaks
- **Character**: Fixed-size chunks with overlap

### Embeddings (`src/embeddings.py`)
- Uses `sentence-transformers/all-MiniLM-L6-v2`
- 384-dimensional vectors
- Batch processing for efficiency
- Singleton pattern for model loading

### Vector DB (`src/vector_db.py`)
- Chroma persistent client
- Stores embeddings, documents, metadata
- Similarity search with cosine distance
- Collection-based organization

### Retriever (`src/retriever.py`)
- Generates query embedding
- Searches for similar documents
- Filters by similarity threshold
- Extracts sources with relevance scores

### Generator (`src/generator.py`)
- Uses OpenAI GPT-3.5-turbo
- Context-aware prompting
- Enforces context-only answers
- Handles missing context gracefully
