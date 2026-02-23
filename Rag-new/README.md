# Intelligent RAG Service

A next-generation RAG (Retrieval-Augmented Generation) service that surpasses current market offerings through advanced agentic intelligence, hybrid search, and fully pluggable architecture.

## 🚀 Key Features

### 1. **Dual Retrieval System**
- **Hybrid Search**: Combines semantic (dense) and keyword (sparse) search using Qdrant
- **Page Indexing**: Sparse vectors provide traditional page-level keyword matching
- **Vector Store**: Dense embeddings for semantic understanding
- **RRF Fusion**: Reciprocal Rank Fusion for optimal result ranking

### 2. **Agentic Intelligence**
- **Hybrid Search**: Combines semantic (dense vectors) and keyword-based (sparse vectors) search using Qdrant
- **Reciprocal Rank Fusion (RRF)**: Intelligently merges results from multiple search strategies
- **Semantic Chunking**: Context-aware document splitting for optimal retrieval

### 2. **Agentic Intelligence**
- **Cross-Questioning**: Asks clarifying questions when context is insufficient (up to 3 iterations)
- **Context Sufficiency Analysis**: Determines if retrieved information is adequate
- **Self-Verification**: Validates generated responses against source documents
- **Query Optimization**: Rewrites and expands queries for comprehensive retrieval

### 3. **Fully Pluggable Architecture**
- **LLM Providers**: OpenAI, Anthropic, Azure OpenAI, Ollama (local models)
- **Storage**: Local filesystem, AWS S3, Azure Blob Storage
- **STT/TTS**: Whisper, AI4Bharat, ElevenLabs
- **Translation**: Google, Azure, AI4Bharat IndicTrans
- Easy to add new providers through standardized plugin interfaces

### 4. **Dual Operating Modes**
- **Menu-Driven Mode**: Structured workflows with predefined decision trees
- **Full RAG Mode**: Open-ended conversational AI with context awareness
- Intelligent mode switching based on user intent

### 5. **Advanced Memory System**
- **Short-Term Memory**: Session-based conversation history
- **Long-Term Memory**: Episodic memory using vector storage
- **Pattern Recognition**: Learns from user questions and preferences
- **Memory Summarization**: Efficient context management

### 6. **Production-Ready Scalability**
- **Multi-Level Caching**: Embedding, retrieval, and generation caches
- **Semantic Caching**: Reuses responses for similar (not just identical) queries
- **Async Processing**: Redis Streams for background task handling
- **Microservices Architecture**: Independent scaling of components
- **Observability**: Comprehensive logging, metrics, and health checks

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        Frontend (React)                      │
│              Menu Interface | Chat Interface                 │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                     FastAPI Backend                          │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐      │
│  │ Mode Router  │  │ Intelligence │  │ Cache Manager│      │
│  │              │  │    Agent     │  │              │      │
│  └──────────────┘  └──────────────┘  └──────────────┘      │
└─────────────────────────────────────────────────────────────┘
                              │
          ┌───────────────────┼───────────────────┐
          ▼                   ▼                   ▼
┌──────────────────┐ ┌──────────────┐  ┌──────────────────┐
│  Plugin Manager  │ │   Hybrid     │  │ Memory Manager   │
│  - LLM Plugins   │ │  Retriever   │  │ - STM (Redis)    │
│  - Storage       │ │ (Qdrant)     │  │ - LTM (Vector)   │
│  - STT/TTS       │ │              │  │ - Patterns       │
│  - Translation   │ └──────────────┘  └──────────────────┘
└──────────────────┘
          │
          ▼
┌─────────────────────────────────────────────────────────────┐
│              Infrastructure Layer                            │
│  Redis (Cache/Memory) | Qdrant (Vectors) | Redis Streams    │
└─────────────────────────────────────────────────────────────┘
```

## 📋 Prerequisites

- Python 3.9+
- Docker & Docker Compose
- Node.js 16+ (for frontend)
- API keys for desired providers (OpenAI, Anthropic, etc.)

## 🚀 Quick Start

### 1. Clone and Setup

```bash
git clone <repository-url>
cd Rag-new
```

### 2. Configure Environment

```bash
cp .env.example .env
# Edit .env with your API keys and configuration
```

### 3. Start Services with Docker

```bash
docker-compose up -d
```

This starts:
- FastAPI backend (port 8000)
- React frontend (port 3000)
- Qdrant vector database (port 6333)
- Redis (port 6379)

### 4. Access the Application

- **Frontend**: http://localhost:3000
- **API Docs**: http://localhost:8000/docs
- **Health Check**: http://localhost:8000/health

### 5. Ingest Documents

```bash
# Via API
curl -X POST http://localhost:8000/admin/ingest \
  -F "file=@sample_doc.pdf" \
  -F "collection=my_knowledge_base"

# Or use the Admin Panel at http://localhost:3000/admin
```

## 🔧 Configuration

Edit `config/config.yaml` to customize:

- **LLM Provider**: Choose between OpenAI, Anthropic, Azure, or Ollama
- **Retrieval Settings**: Adjust chunk size, overlap, top-k results
- **Intelligence Settings**: Configure cross-question iterations, context thresholds
- **Cache Settings**: TTL, cache strategies
- **Plugin Selection**: Enable/disable specific plugins

Example:
```yaml
llm:
  provider: openai  # openai | anthropic | azure | ollama
  model: gpt-4
  temperature: 0.7
  fallback: ollama  # Fallback provider if primary fails

retrieval:
  chunk_size: 512
  chunk_overlap: 50
  top_k: 5
  hybrid_alpha: 0.7  # Balance between semantic (1.0) and keyword (0.0)

intelligence:
  max_clarification_questions: 3
  context_sufficiency_threshold: 0.75
  enable_self_verification: true
```

## 📚 API Endpoints

### Chat
- `POST /chat` - Send a message
- `POST /chat/stream` - Streaming responses
- `POST /chat/clarify` - Answer clarification questions

### Admin
- `POST /admin/ingest` - Upload and index documents
- `GET /admin/plugins` - List available plugins
- `PUT /admin/config` - Update configuration

### Health
- `GET /health` - System health check
- `GET /metrics` - Prometheus metrics

## 🧪 Testing

```bash
# Run all tests
pytest tests/ -v

# Specific test suites
pytest tests/test_plugins.py -v
pytest tests/test_retrieval.py -v
pytest tests/test_intelligence.py -v

# Load testing
locust -f tests/load_test.py
```

## 🔌 Adding New Plugins

### Example: New LLM Provider

```python
# plugins/llm/custom_llm.py
from core.plugins.plugin_base import BaseLLMPlugin

class CustomLLMPlugin(BaseLLMPlugin):
    def __init__(self, config):
        self.api_key = config.get("api_key")
        self.model = config.get("model")
    
    async def generate(self, prompt, **kwargs):
        # Your implementation
        return response
    
    async def health_check(self):
        # Check if service is available
        return {"status": "healthy"}
```

Register in `config/config.yaml`:
```yaml
llm:
  provider: custom_llm
  config:
    api_key: your-key
    model: your-model
```

## 📊 Monitoring

Access metrics at `/metrics`:
- Request latency
- Cache hit rates
- Retrieval accuracy
- LLM token usage
- Plugin health status

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## 📄 License

MIT License - See LICENSE file for details

## 🙏 Acknowledgments

- Built on advanced RAG research from 2025-2026
- Inspired by agentic RAG patterns
- Leverages Qdrant for hybrid search
- LangChain for LLM orchestration

## 📞 Support

For issues and questions:
- GitHub Issues: [repository-url]/issues
- Documentation: [docs-url]

---

**Built with ❤️ for next-generation intelligent conversational AI**
