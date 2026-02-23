# 🚀 Run Guide: Intelligent RAG Service

This guide provides step-by-step instructions to get the system up and running. The architecture is designed to be resilient and will work even if some optional components (like Redis or Translation) are unavailable.

## 📋 Prerequisites

- **Python 3.10+**
- **Docker & Docker Compose** (Recommended for Qdrant)
- **Node.js 18+** (For the Frontend)

---

## 🛠️ Step 1: Environment Setup

1. **Clone/Navigate to the directory:**
   ```bash
   cd /home/ttpl-rt-257/Rag-new
   ```

2. **Create a Virtual Environment (Optional but Recommended):**
   ```bash
   python -m venv venv
   source venv/bin/activate  # Linux/Mac
   # venv\Scripts\activate  # Windows
   ```

3. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Prepare Environment Variables:**
   ```bash
   cp .env.example .env
   ```
   Open `.env` and add your **GEMINI_API_KEY** or **OPENAI_API_KEY**. The system will prioritize Gemini if configured in `config/config.yaml`.

---

## 🏗️ Step 2: Start Infrastructure (Vector DB)

The system requires **Qdrant** for vector storage.

1. **Start Qdrant (and Redis if available):**
   ```bash
   docker-compose up -d
   ```
   *Note: If you don't have Docker, you can run Qdrant locally, but Docker is the easiest way.*

---

## 🚀 Step 3: Run the Backend

You can run the backend directly using Uvicorn:

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

- **API Documentation:** [http://localhost:8000/docs](http://localhost:8000/docs)
- **Health Check:** [http://localhost:8000/health](http://localhost:8000/health)

---

## 🎨 Step 4: Run the Frontend

1. **Navigate to the frontend directory:**
   ```bash
   cd frontend
   ```

2. **Install node modules:**
   ```bash
   npm install
   ```

3. **Start the development server:**
   ```bash
   npm run dev
   ```

- **Frontend UI:** [http://localhost:3000](http://localhost:3000)

---

## 🧪 Step 5: Testing Multi-Persona Logic

To verify that the different personas (Medical, Legal, Tech Support) are working with their isolated indices and memory:

```bash
python demo_multi_persona.py
```

---

## 💡 Important Notes on Fallbacks

- **No Redis?** No problem. The `MemoryManager` will automatically fall back to an in-memory dictionary. Conversation history will work but will reset if the backend server restarts.
- **No Translation/STT/TTS?** The core RAG functionality remains fully operational. These are optional pluggable features.
- **Agnostic LLM:** You can switch between Gemini and OpenAI in `config/config.yaml` at any time without changing a single line of code.

---

## 📁 Summary of Commands

| Component | Command |
|-----------|---------|
| **Infrastructure** | `docker-compose up -d` |
| **Backend** | `uvicorn api.main:app --reload` |
| **Frontend** | `cd frontend && npm run dev` |
| **Demo** | `python demo_multi_persona.py` |
| **Cleanup** | `docker-compose down` |
