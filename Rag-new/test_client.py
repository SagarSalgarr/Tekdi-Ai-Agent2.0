"""
Simple test client for the RAG service.
"""

import asyncio
import httpx


async def test_rag_service():
    """Test the RAG service API."""
    base_url = "http://localhost:8000"
    
    async with httpx.AsyncClient(timeout=60.0) as client:
        # 1. Health check
        print("=== Health Check ===")
        response = await client.get(f"{base_url}/health")
        print(response.json())
        print()
        
        # 2. Ingest a sample document
        print("=== Ingesting Sample Document ===")
        sample_doc = """
        Python is a high-level, interpreted programming language.
        It was created by Guido van Rossum and first released in 1991.
        Python emphasizes code readability with its notable use of significant indentation.
        
        Python is dynamically typed and garbage-collected.
        It supports multiple programming paradigms, including structured,
        object-oriented, and functional programming.
        """
        
        ingest_response = await client.post(
            f"{base_url}/ingest",
            json={
                "text": sample_doc,
                "metadata": {"source": "python_intro.txt"}
            }
        )
        print(ingest_response.json())
        print()
        
        # Wait for indexing
        await asyncio.sleep(2)
        
        # 3. Ask a question (should get answer)
        print("=== Asking Question (Clear) ===")
        chat_response = await client.post(
            f"{base_url}/chat",
            json={
                "query": "Who created Python?",
                "session_id": "test_session_1"
            }
        )
        result = chat_response.json()
        print(f"Type: {result['type']}")
        if result['type'] == 'answer':
            print(f"Answer: {result['data']['answer']}")
            print(f"Confidence: {result['data']['confidence']}")
        print()
        
        # 4. Ask an ambiguous question (should get clarification)
        print("=== Asking Ambiguous Question ===")
        chat_response = await client.post(
            f"{base_url}/chat",
            json={
                "query": "Tell me about it",
                "session_id": "test_session_2"
            }
        )
        result = chat_response.json()
        print(f"Type: {result['type']}")
        if result['type'] == 'clarification_needed':
            print("Clarification Questions:")
            for q in result['data'].get('questions', []):
                print(f"  - {q['question']}")
                print(f"    Reason: {q['reason']}")
        print()
        
        # 5. Get stats
        print("=== Service Statistics ===")
        stats_response = await client.get(f"{base_url}/stats")
        print(stats_response.json())


if __name__ == "__main__":
    print("Testing Intelligent RAG Service")
    print("=" * 50)
    print()
    asyncio.run(test_rag_service())
