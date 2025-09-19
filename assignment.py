import chromadb
import json
from typing import List, Dict

import re
from openai import OpenAI
import os
# from test_questions import TEST_QUESTIONS  # Not needed when using question variable
# load key from dot env
import dotenv
dotenv.load_dotenv()

# Initialize OpenAI client (set your API key as environment variable)
openai_client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))


# Initialize ChromaDB client and collection
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_collection("pywa_docs")

# Load raw chunks
with open('pywa_chunks.json', 'r', encoding='utf-8') as f:
    chunks_data = json.load(f)


def search_and_answer(question: str) -> Dict:
    """
    Smart search function for PyWA documentation that combines semantic search with keyword boosting.

    Args:
        question: The user's question about PyWA

    Returns:
        Dictionary containing answer, sources, and top chunks with scores
    """

    # 1. Semantic Search - Query ChromaDB for top 5 semantically similar chunks
    semantic_results = collection.query(
        query_texts=[question],
        n_results=5
    )

    # Extract semantic results
    semantic_chunks = []
    if semantic_results['documents'] and semantic_results['documents'][0]:
        for i, doc in enumerate(semantic_results['documents'][0]):
            chunk_id = semantic_results['ids'][0][i]
            distance = semantic_results['distances'][0][i]
            # print(semantic_results['distances'][0][i])  # Debug: distance values
            # Convert distance to similarity score (lower distance = higher similarity)
            # Use 1/(1+distance) to ensure positive scores for all distances
            semantic_score = 1.0 / (1.0 + distance)

            # Find the corresponding chunk metadata
            chunk_metadata = None
            for chunk in chunks_data['chunks']:
                if chunk['id'] == chunk_id:
                    chunk_metadata = chunk['metadata']
                    break

            semantic_chunks.append({
                'content': doc,
                'score': semantic_score,
                'source': chunk_metadata['url'] if chunk_metadata else 'Unknown',
                'chunk_id': chunk_id,
                'boost_applied': False
            })

    # 2. Keyword Boosting - Find chunks with exact matches for function names
    question_lower = question.lower()

    # PyWA keywords for boosting
    high_priority_keywords = ["send_message", "send_text", "webhook", "WhatsApp"]
    medium_priority_keywords = [
        "send_image", "send_video", "send_audio", "send_document",
        "send_location", "send_contact", "send_sticker", "send_template"
    ]
    low_priority_keywords = [
        "on_message", "on_callback_button", "client", "reply", "react"
    ]

    all_keywords = high_priority_keywords + medium_priority_keywords + low_priority_keywords
    found_keywords = []
    for keyword in all_keywords:
        if keyword.lower() in question_lower:
            found_keywords.append(keyword.lower())

    # Apply keyword boosting to semantic results
    boosted_chunks = []
    for chunk in semantic_chunks:
        content_lower = chunk['content'].lower()
        boost_score = 0.0

        # Check for keyword matches in content
        for keyword in found_keywords:
            if keyword in content_lower:
                if keyword in [k.lower() for k in high_priority_keywords]:
                    boost_score += 0.3  # High boost
                elif keyword in [k.lower() for k in medium_priority_keywords]:
                    boost_score += 0.2  # Medium boost
                else:
                    boost_score += 0.1  # Low boost

        # Also boost if content contains function-like patterns
        function_patterns = [r'\b\w+\(\)', r'@\w+\.', r'\.\w+\(']
        for pattern in function_patterns:
            if re.search(pattern, chunk['content']):
                boost_score += 0.05

        # Calculate final score
        final_score = chunk['score'] + boost_score

        boosted_chunks.append({
            'content': chunk['content'],
            'rag_score': round(chunk['score'], 2),
            'keyword_boost': round(boost_score, 2),
            'score': round(min(final_score, 1.0), 2),  # Cap at 1.0 and round to 2 decimals
            'source': chunk['source']
        })

    # 3. Smart Ranking - Sort by combined score
    boosted_chunks.sort(key=lambda x: x['score'], reverse=True)

    # Take top chunks for response, and a few more for GPT context
    # gpt_chunks = boosted_chunks[:3]
    top_chunks = boosted_chunks[:3]

    # 4. Generate answer from top chunks using OpenAI GPT
    if not top_chunks:
        return {
            "answer": "I couldn't find relevant information about your question in the PyWA documentation.",
            "sources": [],
            "top_chunks": []
        }

    # Extract unique sources
    sources = list(set([chunk['source'] for chunk in top_chunks if chunk['source'] != 'Unknown']))

    # Generate answer using OpenAI GPT (with slightly more context)
    answer = generate_answer_with_gpt(question, top_chunks)

    # Limit content to 100 characters for response JSON
    response_chunks = []
    for chunk in top_chunks:
        preview = chunk['content'][:100] + "..." if len(chunk['content']) > 100 else chunk['content']
        response_chunks.append({
            'content': preview,
            'rag_score': chunk.get('rag_score', None),
            'keyword_boost': chunk.get('keyword_boost', None),
            'score': chunk['score'],
            'source': chunk['source']
        })

    return {
        "answer": answer,
        "sources": sources,
        "top_chunks": response_chunks
    }

def generate_answer_with_gpt(question: str, top_chunks: List[Dict]) -> str:
    """
    Generate answer using OpenAI GPT based on the question and top chunks.
    """
    if not top_chunks:
        return "I couldn't find relevant information about your question in the PyWA documentation."

    # Combine content from top chunks
    context = ""
    for i, chunk in enumerate(top_chunks, 1):
        snippet = chunk['content'][:4000]  # Currently capping due to token constraints - Chunk size too large (Save on cost will change in prod)
        context += f"Chunk {i}:\n{snippet}\n\n"

    # Create prompt for GPT (keep it simple and user-friendly)
    prompt = (
        "You are a helpful assistant for the PyWA (Python WhatsApp API) docs. "
        "Answer in simple, clear language that a developer can follow. "
        "Prefer short bullet points and include one short code example if helpful. "
        "Start the answer with: 'Based on the PyWA documentation,' and keep it under ~10 lines."
    )

    user_message = (
        f"Question: {question}\n\n"
        f"Documentation Context (snippets):\n{context}"
    )
    user_message = f"Question: {question}\n\nDocumentation Context:\n{context}"

    try:
        # Call OpenAI GPT API
        response = openai_client.chat.completions.create(
            model="gpt-5",
            messages=[
                {"role": "system", "content": prompt},
                {"role": "user", "content": user_message}
            ],
            max_completion_tokens=10000
        )

        # Persist raw OpenAI response for debugging
        try:
            debug_payload = response.model_dump()  # pydantic models in SDK v1
        except Exception:
            # Manual extraction fallback
            debug_payload = {
                "id": getattr(response, "id", None),
                "model": getattr(response, "model", "gpt-5"),
                "usage": getattr(response, "usage", None),
                "choices": []
            }
            try:
                for ch in getattr(response, "choices", []):
                    debug_payload["choices"].append({
                        "index": getattr(ch, "index", None),
                        "finish_reason": getattr(ch, "finish_reason", None),
                        "message": {
                            "role": getattr(ch.message, "role", None),
                            "content": getattr(ch.message, "content", None)
                        }
                    })
            except Exception:
                pass
        with open("openai_response.json", "w") as f:
            json.dump(debug_payload, f, indent=2)

        # Extract answer content
        answer = response.choices[0].message.content.strip() if getattr(response, "choices", None) else ""
        if not answer:
            # Retry once with a much shorter context and stricter prompt
            minimal_context = top_chunks[0]['content'][:300]
            retry_prompt = (
                "You are a helpful assistant for PyWA docs. "
                "Answer in 5-8 short lines, plain language, with one tiny code example if needed."
            )
            retry_user = f"Question: {question}\n\nContext:\n{minimal_context}"
            retry_resp = openai_client.chat.completions.create(
                model="gpt-5",
                messages=[
                    {"role": "system", "content": retry_prompt},
                    {"role": "user", "content": retry_user}
                ],
                max_completion_tokens=10000
            )
            try:
                with open("openai_response_retry.json", "w") as f:
                    json.dump(retry_resp.model_dump(), f, indent=2)
            except Exception:
                pass
            answer = retry_resp.choices[0].message.content.strip() if getattr(retry_resp, "choices", None) else ""
            if not answer:
                return f"Based on the PyWA documentation: {top_chunks[0]['content'][:200]}..."
            return answer
        return answer

    except Exception as e:
        # Fallback to simple answer if OpenAI fails
        with open("openai_response.json", "w") as f:
            json.dump({"error": str(e)}, f, indent=2)
        print(f"OpenAI API error: {e}")
        print("💡 Using fallback answer generation...")
        return f"Based on the PyWA documentation: {top_chunks[0]['content'][:200]}..."

# Test the function
if __name__ == "__main__":
    import sys
    question = "How do I handle incoming webhooks?"
    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
    DevMode = False

    print(f"🤖 Question: {question}")
    print("=" * 60)

    result = search_and_answer(question)

    # Always dump result to JSON file
    with open('result.json', 'w') as f:
        json.dump(result, f, indent=2)

    if DevMode:
        # Full detailed output when DevMode = True
        print(f"\n💡 Answer:")
        print(f"   {result['answer']}")

        print(f"\n📚 Sources ({len(result['sources'])}):")
        for i, source in enumerate(result['sources'], 1):
            print(f"   {i}. {source}")

        print(f"\n🔍 Top Chunks:")
        for i, chunk in enumerate(result['top_chunks'], 1):
            rag = chunk.get('rag_score')
            kw = chunk.get('keyword_boost')
            rag_s = f"{rag:.2f}" if isinstance(rag, (int, float)) else "-"
            kw_s = f"{kw:.2f}" if isinstance(kw, (int, float)) else "-"
            print(f"   {i}. Score: total={chunk['score']:.2f} (rag={rag_s} + kw={kw_s})")
            print(f"      Source: {chunk['source']}")
            print(f"      Content: {chunk['content']}")  # Full content when DevMode = True
            print()

        print("=" * 60)
        print("\n📋 JSON Output:")
        print(json.dumps(result, indent=2))
    else:
        # Simple output when DevMode = False - just answer and glimpses
        print(f"\n💡 Answer:")
        print(f"{result['answer']}")

        print(f"\n🔍 Top Chunks Preview:")
        for i, chunk in enumerate(result['top_chunks'][:3], 1):  # Show only top 3
            rag = chunk.get('rag_score')
            kw = chunk.get('keyword_boost')
            rag_s = f"{rag:.2f}" if isinstance(rag, (int, float)) else "-"
            kw_s = f"{kw:.2f}" if isinstance(kw, (int, float)) else "-"
            print(f"   {i}. Score: total={chunk['score']:.2f} (rag={rag_s} + kw={kw_s}) | {chunk['content'][:50]}...")
        print()
