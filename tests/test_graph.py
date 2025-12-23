"""
Test script for knowledge graph construction (Task 2).
"""

import sys
import json
import yaml
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from graph.knowledge_graph import KnowledgeGraphBuilder


def load_config():
    """Load configuration from config.yaml"""
    config_path = Path(__file__).parent.parent / "config.yaml"
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def test_task2():
    """Test Task 2: Knowledge Graph Construction"""
    print("=" * 60)
    print("Task 2: Testing Knowledge Graph Construction")
    print("=" * 60)
    
    # Load config
    config = load_config()
    
    # Load chunks
    print("\n[Step 0] Loading chunks...")
    chunks_path = Path(__file__).parent.parent / config['paths']['chunks_path']
    
    if not chunks_path.exists():
        print(f"ERROR: Chunks file not found at {chunks_path}")
        print("Please run Task 1 first (test_chunking.py)")
        return False
    
    with open(chunks_path, 'r', encoding='utf-8') as f:
        chunks = json.load(f)
    
    print(f"✓ Loaded {len(chunks)} chunks")
    
    # Initialize knowledge graph builder
    print("\n[Step 1] Initializing knowledge graph builder...")
    kg_builder = KnowledgeGraphBuilder(config)
    
    # Build knowledge graph (without summaries for faster testing)
    print("\n[Step 2] Building knowledge graph...")
    print("Note: Community summaries require Ollama LLM. Set generate_summaries=True to enable.")
    
    try:
        graph = kg_builder.build(chunks, generate_summaries=False)
        print("✓ Knowledge graph built successfully")
    except Exception as e:
        print(f"ERROR: Failed to build knowledge graph: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Display statistics
    print("\n[Step 3] Graph Statistics:")
    stats = kg_builder.graph_builder.get_graph_stats()
    for key, value in stats.items():
        print(f"  - {key}: {value}")
    
    # Display sample entities
    print("\n[Step 4] Sample Entities:")
    if kg_builder.graph:
        nodes = list(kg_builder.graph.nodes())[:10]
        for i, node in enumerate(nodes, 1):
            node_data = kg_builder.graph.nodes[node]
            print(f"  {i}. {node} ({node_data.get('label', 'N/A')}, freq={node_data.get('frequency', 0)})")
    
    # Display sample communities
    print("\n[Step 5] Sample Communities:")
    if kg_builder.communities:
        for comm_id, entities in list(kg_builder.communities.items())[:5]:
            print(f"  Community {comm_id}: {len(entities)} entities")
            print(f"    Sample entities: {', '.join(list(entities)[:5])}")
    
    # Save graph
    print("\n[Step 6] Saving knowledge graph...")
    graph_path = Path(__file__).parent.parent / config['paths']['graph_path']
    graph_path.parent.mkdir(parents=True, exist_ok=True)
    
    kg_builder.save(str(graph_path))
    print(f"✓ Saved knowledge graph to {graph_path}")
    
    print("\n" + "=" * 60)
    print("Task 2: Knowledge Graph Construction - COMPLETE ✓")
    print("=" * 60)
    print("\nNote: To generate community summaries, ensure Ollama is running")
    print("      and set generate_summaries=True in the build() call.")
    
    return True


if __name__ == "__main__":
    success = test_task2()
    sys.exit(0 if success else 1)

