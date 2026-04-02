"""
Knowledge Graph Builder Module
Uses Gemini to extract entities and relationships from text chunks,
builds a NetworkX directed graph, and exports interactive visualizations.
"""

import json
import re
import asyncio
import networkx as nx
from pyvis.network import Network
from pathlib import Path
from google import genai
from backend.config import settings
from backend.pdf_processor import TextChunk

# Initialize Gemini client
client = genai.Client(api_key=settings.GEMINI_API_KEY)

EXTRACTION_PROMPT = """You are an expert knowledge graph builder. Analyze the following text sections and extract entities and relationships from ALL of them.

{text_sections}

Extract ALL important entities (people, organizations, concepts, technologies, locations, dates, events) and their relationships from every section above.

Return a valid JSON object with this exact structure:
{{
  "entities": [
    {{"name": "Entity Name", "type": "PERSON|ORGANIZATION|CONCEPT|TECHNOLOGY|LOCATION|EVENT|DATE|OTHER", "description": "Brief description"}}
  ],
  "relationships": [
    {{"source": "Entity Name 1", "target": "Entity Name 2", "relation": "relationship type", "description": "Brief description of the relationship"}}
  ]
}}

Rules:
- Entity names should be normalized (e.g., "AI" and "Artificial Intelligence" should be "Artificial Intelligence")
- Keep entity names concise but clear
- Extract at least 3-5 entities and 2-4 relationships per section if possible
- Relationships should be meaningful and specific (not vague like "is related to")
- Output ONLY the JSON, no markdown code blocks, no extra text

JSON:"""


# Rate limiting: Gemini free tier ≈ 15 RPM for generation
BATCH_SIZE = 3  # chunks per API call — reduces total calls by 3x
EXTRACTION_DELAY = 4.5  # seconds between LLM calls (~13 RPM, safely under 15 RPM limit)
MAX_EXTRACTION_RETRIES = 5


async def extract_entities_and_relations(texts: list[str]) -> dict:
    """
    Use Gemini to extract entities and relationships from a batch of texts.
    Returns a dict with 'entities' and 'relationships' keys.
    """
    # Format multiple text sections
    text_sections = ""
    for i, text in enumerate(texts):
        text_sections += f"--- Section {i+1} ---\n{text[:3000]}\n\n"

    for attempt in range(MAX_EXTRACTION_RETRIES):
        try:
            response = await client.aio.models.generate_content(
                model=settings.LLM_MODEL,
                contents=EXTRACTION_PROMPT.format(text_sections=text_sections),
            )
            
            raw = response.text.strip()
            
            # Clean up response - remove markdown code blocks if present
            if raw.startswith("```"):
                raw = re.sub(r'^```(?:json)?\s*', '', raw)
                raw = re.sub(r'\s*```$', '', raw)
            
            result = json.loads(raw)
            
            # Validate structure
            if "entities" not in result:
                result["entities"] = []
            if "relationships" not in result:
                result["relationships"] = []
                
            return result
        except Exception as e:
            error_str = str(e)
            if "429" in error_str or "RESOURCE_EXHAUSTED" in error_str:
                wait_time = 15 * (2 ** attempt)  # Exponential backoff: 15s, 30s, 60s, 120s, 240s
                print(f"[GraphBuilder] Rate limited, waiting {wait_time}s (attempt {attempt+1}/{MAX_EXTRACTION_RETRIES})...", flush=True)
                await asyncio.sleep(wait_time)
            elif isinstance(e, json.JSONDecodeError):
                print(f"[GraphBuilder] JSON parse error: {e}", flush=True)
                return {"entities": [], "relationships": []}
            else:
                print(f"[GraphBuilder] Extraction error: {e}", flush=True)
                if attempt == MAX_EXTRACTION_RETRIES - 1:
                    return {"entities": [], "relationships": []}
                await asyncio.sleep(3)
    
    return {"entities": [], "relationships": []}


def normalize_entity_name(name: str) -> str:
    """Normalize entity name for deduplication."""
    return name.strip().lower().replace("  ", " ")


async def build_knowledge_graph(chunks: list[TextChunk], doc_id: str) -> nx.DiGraph:
    """
    Build a knowledge graph from document chunks.
    1. Extract entities and relations from each chunk via LLM
    2. Normalize and deduplicate entities
    3. Build NetworkX DiGraph
    4. Save graph to JSON
    """
    G = nx.DiGraph()
    
    entity_registry = {}  # normalized_name -> {name, type, description, chunks}
    all_relations = []
    
    total = len(chunks)
    num_batches = (total + BATCH_SIZE - 1) // BATCH_SIZE
    print(f"[GraphBuilder] Processing {total} chunks in {num_batches} batches (batch size={BATCH_SIZE}) for doc {doc_id}...", flush=True)
    
    failed_batches = 0
    for batch_idx in range(num_batches):
        batch_start = batch_idx * BATCH_SIZE
        batch_end = min(batch_start + BATCH_SIZE, total)
        batch_chunks = chunks[batch_start:batch_end]
        
        print(f"[GraphBuilder] Batch {batch_idx+1}/{num_batches} (chunks {batch_start+1}-{batch_end}/{total})...", flush=True)
        
        try:
            result = await extract_entities_and_relations([c.text for c in batch_chunks])
        except Exception as e:
            print(f"[GraphBuilder] Skipping batch {batch_idx+1} due to error: {e}", flush=True)
            failed_batches += 1
            continue
        
        # Process entities — associate with all chunks in the batch
        batch_chunk_ids = {c.id for c in batch_chunks}
        for entity in result.get("entities", []):
            name = entity.get("name", "").strip()
            if not name or len(name) < 2:
                continue
                
            norm_name = normalize_entity_name(name)
            
            if norm_name in entity_registry:
                # Update existing entity
                entity_registry[norm_name]["chunks"].update(batch_chunk_ids)
                if entity.get("description"):
                    entity_registry[norm_name]["description"] = entity["description"]
            else:
                entity_registry[norm_name] = {
                    "name": name,  # Keep original casing
                    "type": entity.get("type", "OTHER"),
                    "description": entity.get("description", ""),
                    "chunks": set(batch_chunk_ids),
                }
        
        # Process relationships
        for rel in result.get("relationships", []):
            source = rel.get("source", "").strip()
            target = rel.get("target", "").strip()
            relation = rel.get("relation", "").strip()
            
            if source and target and relation:
                all_relations.append({
                    "source": normalize_entity_name(source),
                    "target": normalize_entity_name(target),
                    "relation": relation,
                    "description": rel.get("description", ""),
                    "chunk_id": batch_chunks[0].id,  # Reference first chunk of batch
                })
        
        # Rate limiting — delay between LLM calls
        if batch_idx < num_batches - 1:
            await asyncio.sleep(EXTRACTION_DELAY)
    
    if failed_batches > 0:
        print(f"[GraphBuilder] Warning: {failed_batches}/{num_batches} batches failed extraction", flush=True)
    
    # Build the graph
    for norm_name, data in entity_registry.items():
        G.add_node(
            norm_name,
            label=data["name"],
            type=data["type"],
            description=data["description"],
            chunks=list(data["chunks"]),
        )
    
    for rel in all_relations:
        if rel["source"] in entity_registry and rel["target"] in entity_registry:
            G.add_edge(
                rel["source"],
                rel["target"],
                relation=rel["relation"],
                description=rel["description"],
                chunk_id=rel["chunk_id"],
            )
    
    print(f"[GraphBuilder] Graph built: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges", flush=True)
    
    # Save graph to JSON
    save_graph(G, doc_id)
    
    return G


def save_graph(G: nx.DiGraph, doc_id: str):
    """Save the graph to a JSON file."""
    graph_path = settings.GRAPH_DIR / f"{doc_id}.json"
    data = nx.node_link_data(G)
    
    # Convert sets to lists for JSON serialization
    for node in data.get("nodes", []):
        if "chunks" in node and isinstance(node["chunks"], set):
            node["chunks"] = list(node["chunks"])
    
    with open(graph_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_graph(doc_id: str) -> nx.DiGraph | None:
    """Load a graph from JSON file."""
    graph_path = settings.GRAPH_DIR / f"{doc_id}.json"
    if not graph_path.exists():
        return None
    
    with open(graph_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    return nx.node_link_graph(data, edges="links")


def delete_graph(doc_id: str):
    """Delete a graph JSON file."""
    graph_path = settings.GRAPH_DIR / f"{doc_id}.json"
    if graph_path.exists():
        graph_path.unlink()
    # Also delete visualization
    viz_path = settings.GRAPH_DIR / f"{doc_id}_viz.html"
    if viz_path.exists():
        viz_path.unlink()


def get_graph_stats(G: nx.DiGraph) -> dict:
    """Get statistics about the knowledge graph."""
    if G is None:
        return {"nodes": 0, "edges": 0, "entity_types": {}, "density": 0}
    
    # Count entity types
    entity_types = {}
    for _, data in G.nodes(data=True):
        etype = data.get("type", "OTHER")
        entity_types[etype] = entity_types.get(etype, 0) + 1
    
    return {
        "nodes": G.number_of_nodes(),
        "edges": G.number_of_edges(),
        "entity_types": entity_types,
        "density": round(nx.density(G), 4) if G.number_of_nodes() > 1 else 0,
        "components": nx.number_weakly_connected_components(G),
    }


def get_entity_neighbors(G: nx.DiGraph, entity_name: str, hops: int = 2) -> dict:
    """
    Get an entity's neighborhood in the graph up to N hops.
    Returns dict with 'entities' and 'relationships'.
    """
    norm_name = normalize_entity_name(entity_name)
    
    if norm_name not in G:
        # Try fuzzy match
        for node in G.nodes():
            if norm_name in node or node in norm_name:
                norm_name = node
                break
        else:
            return {"entities": [], "relationships": [], "chunks": set()}
    
    # BFS to find neighbors within N hops
    visited = {norm_name}
    frontier = {norm_name}
    all_relationships = []
    all_chunks = set()
    
    for hop in range(hops):
        next_frontier = set()
        for node in frontier:
            # Outgoing edges
            for _, target, data in G.out_edges(node, data=True):
                if target not in visited:
                    next_frontier.add(target)
                all_relationships.append({
                    "source": G.nodes[node].get("label", node),
                    "target": G.nodes[target].get("label", target),
                    "relation": data.get("relation", ""),
                    "chunk_id": data.get("chunk_id", ""),
                })
                if data.get("chunk_id"):
                    all_chunks.add(data["chunk_id"])
            
            # Incoming edges
            for source, _, data in G.in_edges(node, data=True):
                if source not in visited:
                    next_frontier.add(source)
                all_relationships.append({
                    "source": G.nodes[source].get("label", source),
                    "target": G.nodes[node].get("label", node),
                    "relation": data.get("relation", ""),
                    "chunk_id": data.get("chunk_id", ""),
                })
                if data.get("chunk_id"):
                    all_chunks.add(data["chunk_id"])
            
            # Add chunks from the node itself
            node_chunks = G.nodes[node].get("chunks", [])
            all_chunks.update(node_chunks)
        
        visited.update(next_frontier)
        frontier = next_frontier
    
    # Get entity info
    entities = []
    for node in visited:
        node_data = G.nodes[node]
        entities.append({
            "name": node_data.get("label", node),
            "type": node_data.get("type", "OTHER"),
            "description": node_data.get("description", ""),
        })
    
    return {
        "entities": entities,
        "relationships": all_relationships,
        "chunks": all_chunks,
    }


# --- Color scheme for entity types ---
ENTITY_COLORS = {
    "PERSON": "#FF6B6B",
    "ORGANIZATION": "#4ECDC4",
    "CONCEPT": "#A78BFA",
    "TECHNOLOGY": "#60A5FA",
    "LOCATION": "#FBBF24",
    "EVENT": "#F97316",
    "DATE": "#94A3B8",
    "OTHER": "#6B7280",
}


def generate_graph_visualization(G: nx.DiGraph, doc_id: str) -> str:
    """
    Generate an interactive HTML visualization of the knowledge graph using pyvis.
    Returns the path to the generated HTML file.
    """
    net = Network(
        height="100%",
        width="100%",
        bgcolor="#0f0f23",
        font_color="#e2e8f0",
        directed=True,
        select_menu=False,
        filter_menu=False,
    )
    
    # Configure physics for nice layout
    net.set_options("""
    {
        "nodes": {
            "borderWidth": 2,
            "borderWidthSelected": 4,
            "font": {
                "size": 14,
                "face": "Inter, sans-serif",
                "color": "#e2e8f0"
            },
            "shadow": {
                "enabled": true,
                "color": "rgba(0,0,0,0.3)",
                "size": 10
            }
        },
        "edges": {
            "color": {
                "inherit": false
            },
            "font": {
                "size": 11,
                "face": "Inter, sans-serif",
                "color": "#94a3b8",
                "strokeWidth": 3,
                "strokeColor": "#0f0f23"
            },
            "arrows": {
                "to": {
                    "enabled": true,
                    "scaleFactor": 0.8
                }
            },
            "smooth": {
                "enabled": true,
                "type": "curvedCW",
                "roundness": 0.2
            },
            "width": 1.5
        },
        "physics": {
            "forceAtlas2Based": {
                "gravitationalConstant": -50,
                "centralGravity": 0.01,
                "springLength": 150,
                "springConstant": 0.08,
                "damping": 0.4
            },
            "solver": "forceAtlas2Based",
            "stabilization": {
                "iterations": 150
            }
        },
        "interaction": {
            "hover": true,
            "tooltipDelay": 200,
            "zoomView": true,
            "dragView": true
        }
    }
    """)
    
    # Add nodes
    for node, data in G.nodes(data=True):
        label = data.get("label", node)
        etype = data.get("type", "OTHER")
        description = data.get("description", "")
        color = ENTITY_COLORS.get(etype, "#6B7280")
        
        # Size based on degree (importance)
        degree = G.degree(node)
        size = max(15, min(40, 15 + degree * 3))
        
        title = f"<b>{label}</b><br>Type: {etype}<br>{description}"
        
        net.add_node(
            node,
            label=label,
            title=title,
            color=color,
            size=size,
            shape="dot",
        )
    
    # Add edges
    for source, target, data in G.edges(data=True):
        relation = data.get("relation", "")
        description = data.get("description", "")
        title = f"{relation}<br>{description}" if description else relation
        
        net.add_edge(
            source,
            target,
            label=relation,
            title=title,
            color="#475569",
        )
    
    # Save to file
    viz_path = settings.GRAPH_DIR / f"{doc_id}_viz.html"
    net.save_graph(str(viz_path))
    
    # Read and modify the HTML to fix styling
    with open(viz_path, "r", encoding="utf-8") as f:
        html = f.read()
    
    # Inject custom styles for dark theme
    custom_style = """
    <style>
        body, html { margin: 0; padding: 0; overflow: hidden; background: #0f0f23; height: 100%; }
        .card { border: none !important; background: transparent !important; margin: 0 !important; padding: 0 !important; border-radius: 0 !important; }
        .card-body { padding: 0 !important; }
        #mynetwork { width: 100% !important; height: 100vh !important; border: none !important; outline: none !important; background: #0f0f23 !important; }
        .vis-network { border: none !important; outline: none !important; }
        canvas { outline: none !important; border: none !important; }
        .vis-tooltip { 
            background: rgba(15, 15, 35, 0.95) !important; 
            border: 1px solid rgba(139, 92, 246, 0.3) !important;
            border-radius: 8px !important;
            color: #e2e8f0 !important;
            padding: 10px !important;
            font-family: Inter, sans-serif !important;
            backdrop-filter: blur(10px);
        }
    </style>
    """
    html = html.replace("</head>", custom_style + "</head>")
    
    # Fix pyvis local file references — replace lib/bindings/utils.js with inline stub
    # Pyvis references this file via a local path which doesn't exist when served through FastAPI
    html = html.replace(
        '            <script src="lib/bindings/utils.js"></script>',
        '            <script>/* vis.js bindings loaded inline */</script>'
    )
    
    with open(viz_path, "w", encoding="utf-8") as f:
        f.write(html)
    
    return str(viz_path)
