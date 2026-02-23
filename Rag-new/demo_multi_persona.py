"""
Multi-Persona Demo - Testing different bot personalities.

This demonstrates how to use multiple personas without changing code!
"""

import asyncio
import httpx
import json


async def demo_multi_persona():
    """Demo different bot personas."""
    base_url = "http://localhost:8000"
    
    async with httpx.AsyncClient(timeout=60.0) as client:
        print("=" * 70)
        print("MULTI-PERSONA RAG SYSTEM DEMO")
        print("=" * 70)
        print()
        
        # 1. List available personas
        print("📋 Step 1: Listing available personas...")
        response = await client.get(f"{base_url}/personas")
        personas = response.json()
        
        print(f"\nAvailable Personas: {len(personas['personas'])}")
        for p in personas['personas']:
            print(f"\n  • {p['display_name']} ({p['name']})")
            print(f"    Description: {p['description']}")
            print(f"    Index: {p['index_name']}")
            print(f"    Tags: {', '.join(p['tags'])}")
        
        print("\n" + "=" * 70)
        
        # 2. Ingest documents for different personas
        print("\n📚 Step 2: Ingesting documents for different personas...")
        
        # Medical knowledge for medical persona
        medical_doc = """
        Diabetes mellitus is a chronic metabolic disease characterized by elevated blood glucose levels.
        Type 1 diabetes results from the pancreas's failure to produce enough insulin.
        Type 2 diabetes begins with insulin resistance, where cells fail to respond to insulin properly.
        Common symptoms include increased thirst, frequent urination, and unexplained weight loss.
        Treatment involves lifestyle modifications, medication, and in some cases, insulin therapy.
        """
        
        await client.post(
            f"{base_url}/ingest",
            json={
                "text": medical_doc,
                "metadata": {"source": "medical_textbook.pdf", "topic": "diabetes"},
                "persona": "medical"  # Ingest to medical index
            }
        )
        print("  ✓ Ingested medical knowledge to 'medical' persona")
        
        # Tech docs for tech_support persona
        tech_doc = """
        Common WiFi troubleshooting steps:
        1. Restart your router by unplugging it for 30 seconds
        2. Check if other devices can connect to the network
        3. Verify your WiFi adapter drivers are up to date
        4. Ensure you're within range of the router
        5. Check for interference from other electronic devices
        6. Verify the correct WiFi password is being used
        If issues persist, try resetting your network settings.
        """
        
        await client.post(
            f"{base_url}/ingest",
            json={
                "text": tech_doc,
                "metadata": {"source": "wifi_troubleshooting.pdf"},
                "persona": "tech_support"  # Ingest to tech support index
            }
        )
        print("  ✓ Ingested tech docs to 'tech_support' persona")
        
        # Legal document for legal persona
        legal_doc = """
        The Freedom of Information Act (FOIA) is a federal law that grants the public
        the right to request access to records from any federal agency.
        Federal agencies are required to disclose information upon receiving a written request,
        except for information protected by nine exemptions and three exclusions.
        Requests must be made in writing and reasonably describe the records sought.
        The agency has 20 business days to respond to a FOIA request.
        """
        
        await client.post(
            f"{base_url}/ingest",
            json={
                "text": legal_doc,
                "metadata": {"source": "foia_guide.pdf"},
                "persona": "legal"  # Ingest to legal index
            }
        )
        print("  ✓ Ingested legal docs to 'legal' persona")
        
        await asyncio.sleep(2)  # Wait for indexing
        
        print("\n" + "=" * 70)
        
        # 3. Chat with different personas
        print("\n💬 Step 3: Chatting with different personas...\n")
        
        # Medical persona
        print("🏥 MEDICAL PERSONA - Asking about diabetes:")
        medical_response = await client.post(
            f"{base_url}/chat",
            json={
                "query": "What are the symptoms of diabetes?",
                "session_id": "medical_user_1",
                "persona": "medical"
            }
        )
        result = medical_response.json()
        print(f"  Type: {result['type']}")
        if result['type'] == 'answer':
            print(f"  Answer: {result['data']['answer'][:200]}...")
            print(f"  Confidence: {result['data']['confidence']:.2%}")
        print()
        
        # Tech Support persona
        print("🔧 TECH SUPPORT PERSONA - Asking about WiFi:")
        tech_response = await client.post(
            f"{base_url}/chat",
            json={
                "query": "My WiFi is not working",
                "session_id": "tech_user_1",
                "persona": "tech_support"
            }
        )
        result = tech_response.json()
        print(f"  Type: {result['type']}")
        if result['type'] == 'clarification_needed':
            print("  Agent is asking clarifying questions:")
            for i, q in enumerate(result['data']['questions'], 1):
                print(f"    {i}. {q['question']}")
        elif result['type'] == 'answer':
            print(f"  Answer: {result['data']['answer'][:200]}...")
        print()
        
        # Legal persona
        print("⚖️  LEGAL PERSONA - Asking about FOIA:")
        legal_response = await client.post(
            f"{base_url}/chat",
            json={
                "query": "How do I file a FOIA request?",
                "session_id": "legal_user_1",
                "persona": "legal"
            }
        )
        result = legal_response.json()
        print(f"  Type: {result['type']}")
        if result['type'] == 'answer':
            print(f"  Answer: {result['data']['answer'][:200]}...")
            print(f"  Confidence: {result['data']['confidence']:.2%}")
        print()
        
        # Test cross-contamination (medical persona shouldn't answer tech questions)
        print("🧪 TESTING ISOLATION - Medical persona asked about WiFi:")
        isolation_response = await client.post(
            f"{base_url}/chat",
            json={
                "query": "How do I fix my WiFi?",
                "session_id": "medical_user_1",
                "persona": "medical"  # Medical persona, tech question
            }
        )
        result = isolation_response.json()
        print(f"  Type: {result['type']}")
        if result['type'] == 'no_answer':
            print(f"  ✓ Properly isolated! Medical persona doesn't have WiFi knowledge")
            print(f"  Message: {result['data']['message']}")
        print()
        
        print("=" * 70)
        print("\n✅ DEMO COMPLETE!")
        print("\n🎯 Key Takeaways:")
        print("  • Each persona has its own knowledge index")
        print("  • Memory is isolated per persona")
        print("  • No code changes needed to add new personas")
        print("  • Just edit core/prompts.py to add new bots!")
        print("\n" + "=" * 70)


if __name__ == "__main__":
    print("\n🚀 Starting Multi-Persona Demo...")
    print("Make sure the RAG service is running (./start.sh)\n")
    asyncio.run(demo_multi_persona())
