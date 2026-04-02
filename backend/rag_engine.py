"""
RAG Engine Module
Dual retrieval engine: Basic RAG (vector-only) vs GraphRAG (graph + vector).
Generates answers with source citations using Gemini.
"""

import time
from google import genai
from backend.config import settings
from backend.vector_store import search as vector_search
from backend.graph_builder import (
    load_graph,
    get_entity_neighbors,
    normalize_entity_name,
)

# Initialize Gemini client
client = genai.Client(api_key=settings.GEMINI_API_KEY)


# --- Prompt Templates ---

BASIC_RAG_PROMPT = """You are a helpful assistant that answers questions based on the provided document context.

CONTEXT (retrieved document chunks):
{context}

USER QUESTION: {question}

Instructions:
- Answer the question based ONLY on the provided context
- If the context doesn't contain enough information, say so clearly
- Include source citations using the format [Page X] after relevant statements
- Be precise and informative
- Answer in the same language as the question

Answer:"""


GRAPH_RAG_PROMPT = """You are an advanced assistant that answers questions using both document context AND a knowledge graph.

DOCUMENT CONTEXT (retrieved chunks):
{context}

KNOWLEDGE GRAPH CONTEXT (entities and relationships found):
{graph_context}

USER QUESTION: {question}

Instructions:
- Answer the question using both the document chunks AND the knowledge graph relationships
- The knowledge graph provides structured relationships between entities - use them to make connections
- Include source citations using the format [Page X] after relevant statements  
- When using graph relationships, mention the connection (e.g., "According to the document, Entity A is related to Entity B through...")
- Be precise, informative, and show how different pieces of information connect
- Answer in the same language as the question

Answer:"""


ENTITY_EXTRACTION_PROMPT = """From the following question, extract the key entities (names, concepts, organizations, technologies) that should be searched in a knowledge graph.

Question: {question}

Return ONLY a JSON array of entity names, nothing else. Example: ["Entity 1", "Entity 2"]

Entities:"""


def extract_query_entities(question: str) -> list[str]:
    """Extract key entities from a user question using Gemini."""
    try:
        response = client.models.generate_content(
            model=settings.LLM_MODEL,
            contents=ENTITY_EXTRACTION_PROMPT.format(question=question),
        )
        raw = response.text.strip()
        # Clean markdown if present
        if raw.startswith("```"):
            raw = raw.strip("`").strip()
            if raw.startswith("json"):
                raw = raw[4:].strip()
        
        import json
        entities = json.loads(raw)
        if isinstance(entities, list):
            return [str(e) for e in entities]
        return []
    except Exception as e:
        print(f"[RAG] Entity extraction error: {e}")
        return []


def format_chunks_as_context(results: list[dict]) -> str:
    """Format search results as context string for the LLM."""
    context_parts = []
    for i, result in enumerate(results):
        meta = result.get("metadata", {})
        page = meta.get("page_number", "?")
        section = meta.get("section", "")
        score = result.get("score", 0)
        
        header = f"[Chunk {i+1} | Page {page}"
        if section:
            header += f" | Section: {section}"
        header += f" | Relevance: {score:.2f}]"
        
        context_parts.append(f"{header}\n{result['text']}")
    
    return "\n\n---\n\n".join(context_parts)


def format_graph_context(graph_data: dict) -> str:
    """Format graph traversal results as context string."""
    parts = []
    
    # Format entities
    if graph_data.get("entities"):
        parts.append("ENTITIES FOUND:")
        for entity in graph_data["entities"]:
            desc = f" — {entity['description']}" if entity.get("description") else ""
            parts.append(f"  • {entity['name']} ({entity['type']}){desc}")
    
    # Format relationships
    if graph_data.get("relationships"):
        parts.append("\nRELATIONSHIPS:")
        seen = set()
        for rel in graph_data["relationships"]:
            key = f"{rel['source']}-{rel['relation']}-{rel['target']}"
            if key not in seen:
                seen.add(key)
                desc = f" ({rel['description']})" if rel.get("description") else ""
                parts.append(f"  • {rel['source']} —[{rel['relation']}]→ {rel['target']}{desc}")
    
    return "\n".join(parts) if parts else "No graph context found."


async def basic_rag(doc_id: str, question: str) -> dict:
    """
    Basic RAG: Vector similarity search only.
    Returns answer, sources, and metrics.
    """
    start_time = time.time()
    
    # 1. Vector search
    results = vector_search(doc_id, question, top_k=settings.TOP_K_BASIC)
    
    if not results:
        return {
            "answer": "Je n'ai trouvé aucun passage pertinent dans le document pour répondre à cette question.",
            "sources": [],
            "metrics": {
                "mode": "Basic RAG",
                "time_seconds": round(time.time() - start_time, 2),
                "chunks_retrieved": 0,
                "entities_found": 0,
                "relationships_found": 0,
            }
        }
    
    # 2. Format context
    context = format_chunks_as_context(results)
    
    # 3. Generate answer
    prompt = BASIC_RAG_PROMPT.format(context=context, question=question)
    
    response = client.models.generate_content(
        model=settings.LLM_MODEL,
        contents=prompt,
    )
    
    # 4. Format sources
    sources = []
    for r in results:
        meta = r.get("metadata", {})
        sources.append({
            "page": meta.get("page_number", "?"),
            "section": meta.get("section", ""),
            "score": round(r.get("score", 0), 3),
            "text_preview": r["text"][:150] + "..." if len(r["text"]) > 150 else r["text"],
        })
    
    elapsed = round(time.time() - start_time, 2)
    
    return {
        "answer": response.text,
        "sources": sources,
        "metrics": {
            "mode": "Basic RAG",
            "time_seconds": elapsed,
            "chunks_retrieved": len(results),
            "entities_found": 0,
            "relationships_found": 0,
        }
    }


async def graph_rag(doc_id: str, question: str) -> dict:
    """
    GraphRAG: Graph traversal + Vector search.
    1. Extract entities from question
    2. Traverse knowledge graph
    3. Enrich with vector search
    4. Generate answer with both contexts
    """
    start_time = time.time()
    
    # 1. Load the knowledge graph
    G = load_graph(doc_id)
    if G is None or G.number_of_nodes() == 0:
        # Fallback to basic RAG if no graph exists
        result = await basic_rag(doc_id, question)
        result["metrics"]["mode"] = "GraphRAG (fallback to Basic — no graph)"
        return result
    
    # 2. Extract entities from the question
    query_entities = extract_query_entities(question)
    
    # 3. Traverse graph for each entity
    all_graph_entities = []
    all_graph_relationships = []
    graph_chunk_ids = set()
    
    for entity in query_entities:
        neighborhood = get_entity_neighbors(
            G, entity, hops=settings.GRAPH_HOPS
        )
        all_graph_entities.extend(neighborhood.get("entities", []))
        all_graph_relationships.extend(neighborhood.get("relationships", []))
        graph_chunk_ids.update(neighborhood.get("chunks", set()))
    
    # Also try matching graph nodes directly with the question keywords
    question_lower = question.lower()
    for node in G.nodes():
        node_label = G.nodes[node].get("label", node).lower()
        if any(word in node_label for word in question_lower.split() if len(word) > 3):
            neighborhood = get_entity_neighbors(G, node, hops=1)
            all_graph_entities.extend(neighborhood.get("entities", []))
            all_graph_relationships.extend(neighborhood.get("relationships", []))
            graph_chunk_ids.update(neighborhood.get("chunks", set()))
    
    # Deduplicate entities
    seen_entities = set()
    unique_entities = []
    for e in all_graph_entities:
        key = normalize_entity_name(e["name"])
        if key not in seen_entities:
            seen_entities.add(key)
            unique_entities.append(e)
    
    # Deduplicate relationships
    seen_rels = set()
    unique_rels = []
    for r in all_graph_relationships:
        key = f"{r['source']}-{r['relation']}-{r['target']}"
        if key not in seen_rels:
            seen_rels.add(key)
            unique_rels.append(r)
    
    # 4. Vector search (enrichment)
    vector_results = vector_search(doc_id, question, top_k=settings.TOP_K_GRAPH)
    
    # 5. Format contexts
    context = format_chunks_as_context(vector_results)
    graph_context = format_graph_context({
        "entities": unique_entities[:settings.GRAPH_MAX_NEIGHBORS],
        "relationships": unique_rels[:20],
    })
    
    # 6. Generate answer with both contexts
    if not vector_results and not unique_entities:
        return {
            "answer": "Je n'ai trouvé aucune information pertinente dans le document ou le graphe de connaissances.",
            "sources": [],
            "graph_data": {"entities": [], "relationships": []},
            "metrics": {
                "mode": "GraphRAG",
                "time_seconds": round(time.time() - start_time, 2),
                "chunks_retrieved": 0,
                "entities_found": 0,
                "relationships_found": 0,
            }
        }
    
    prompt = GRAPH_RAG_PROMPT.format(
        context=context,
        graph_context=graph_context,
        question=question,
    )
    
    response = client.models.generate_content(
        model=settings.LLM_MODEL,
        contents=prompt,
    )
    
    # 7. Format sources
    sources = []
    for r in vector_results:
        meta = r.get("metadata", {})
        sources.append({
            "page": meta.get("page_number", "?"),
            "section": meta.get("section", ""),
            "score": round(r.get("score", 0), 3),
            "text_preview": r["text"][:150] + "..." if len(r["text"]) > 150 else r["text"],
        })
    
    elapsed = round(time.time() - start_time, 2)
    
    return {
        "answer": response.text,
        "sources": sources,
        "graph_data": {
            "entities": unique_entities[:settings.GRAPH_MAX_NEIGHBORS],
            "relationships": unique_rels[:20],
            "query_entities": query_entities,
        },
        "metrics": {
            "mode": "GraphRAG",
            "time_seconds": elapsed,
            "chunks_retrieved": len(vector_results),
            "entities_found": len(unique_entities),
            "relationships_found": len(unique_rels),
        }
    }


async def compare_rag(doc_id: str, question: str) -> dict:
    """
    Run both Basic RAG and GraphRAG on the same question.
    Returns both results for side-by-side comparison.
    """
    basic_result = await basic_rag(doc_id, question)
    graph_result = await graph_rag(doc_id, question)
    
    return {
        "question": question,
        "basic_rag": basic_result,
        "graph_rag": graph_result,
    }
