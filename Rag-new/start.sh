#!/bin/bash

# Enhanced Quick start script for RAG Service with Frontend

echo "=== Intelligent RAG Service Setup ==="
echo

# 1. Environment Configuration
if [ ! -f ".env" ]; then
    echo "Creating .env file from template..."
    cp .env.example .env
    echo "⚠️  Please edit .env and add your API keys (GEMINI_API_KEY or OPENAI_API_KEY)"
    echo
    read -p "Press Enter after updating .env file..."
fi

# 2. Start Infrastructure (Optional but recommended)
echo "1. Checking Infrastructure (Qdrant)..."
if command -v docker-compose &> /dev/null; then
    docker-compose up -d qdrant
    echo "✓ Qdrant started via Docker"
else
    echo "⚠️  Docker not found. Ensure Qdrant is running locally on port 6333"
fi

echo "Note: Redis is optional. If not running, system will use local memory fallback."
echo

# 3. Start Backend
echo "2. Starting Backend API..."
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload &
BACKEND_PID=$!

# 4. Start Frontend
echo "3. Starting Frontend..."
cd frontend
if [ ! -d "node_modules" ]; then
    npm install
fi
npm run dev &
FRONTEND_PID=$!
cd ..

echo
echo "=== Services Ready! ==="
echo "🚀 UI:       http://localhost:3000"
echo "🚀 API:      http://localhost:8000"
echo "🚀 Docs:     http://localhost:8000/docs"
echo
echo "💡 The system is now running with Multi-Persona support!"
echo "   Try the demo: python demo_multi_persona.py"
echo
echo "Press CTRL+C to stop all services"

# Handle shutdown
trap "kill $BACKEND_PID $FRONTEND_PID; exit" INT
wait
