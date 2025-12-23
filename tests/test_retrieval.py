"""
Test script for retrieval implementation (Task 3).
"""

import sys
import json
import pickle
import yaml
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from retrieval.local_search import LocalGraphRAGSearch
from retrieval.global_search import GlobalGraphRAGSearch
from retrieval.ranker import Ranker


def load_config():
    """Load configuration from config.yaml"""
    config_path = Path(__file__).parent.parent / "config.yaml"
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def test_task3():
    """Test Task 3: Retrieval Implementation"""
    print("=" * 60)
    print("Task 3: Testing Retrieval Implementation")
    print("=" * 60)
    
    # Load config
    config = load_config()
    retrieval_config = config['retrieval']
    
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
    
    # Load knowledge graph
    print("\n[Step 1] Loading knowledge graph...")
    graph_path = Path(__file__).parent.parent / config['paths']['graph_path']
    
    if not graph_path.exists():
        print(f"ERROR: Knowledge graph not found at {graph_path}")
        print("Please run Task 2 first (test_graph.py)")
        return False
    
    with open(graph_path, 'rb') as f:
        graph_data = pickle.load(f)
    
    graph = graph_data['graph']
    print(f"✓ Loaded graph: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges")
    
    # Test queries
    test_queries = [
        "What is the caste system?",
        "Who is Ambedkar?",
        "What are the main themes in the book?",
        "What is the relationship between caste and Hinduism?"
    ]
    
    # Test Local Search (Equation 4)
    print("\n" + "=" * 60)
    print("Testing Local Graph RAG Search (Equation 4)")
    print("=" * 60)
    
    local_search = LocalGraphRAGSearch(
        embedding_model=config['chunking']['embedding_model'],
        tau_e=retrieval_config['local_search']['tau_e'],
        tau_d=retrieval_config['local_search']['tau_d'],
        top_k=retrieval_config['local_search']['top_k']
    )
    
    for i, query in enumerate(test_queries[:2], 1):  # Test first 2 queries
        print(f"\n[Query {i}] {query}")
        local_results = local_search.search(query, graph, chunks)
        
        print(f"  ✓ Retrieved {len(local_results)} chunks")
        if local_results:
            print(f"  Top result (score={local_results[0].get('retrieval_score', 0):.4f}):")
            print(f"    {local_results[0].get('text', '')[:150]}...")
            if local_results[0].get('matched_entities'):
                print(f"    Matched entities: {', '.join(local_results[0]['matched_entities'][:3])}")
    
    # Test Global Search (Equation 5)
    print("\n" + "=" * 60)
    print("Testing Global Graph RAG Search (Equation 5)")
    print("=" * 60)
    
    global_search = GlobalGraphRAGSearch(
        embedding_model=config['chunking']['embedding_model'],
        top_k_communities=retrieval_config['global_search']['top_k_communities'],
        top_k_points=retrieval_config['global_search']['top_k_points']
    )
    
    for i, query in enumerate(test_queries[:2], 1):  # Test first 2 queries
        print(f"\n[Query {i}] {query}")
        global_results = global_search.search(query, graph, chunks)
        
        print(f"  ✓ Retrieved {len(global_results)} points")
        if global_results:
            print(f"  Top point (score={global_results[0].get('score', 0):.4f}):")
            print(f"    {global_results[0].get('text', '')[:150]}...")
    
    # Test Ranker
    print("\n" + "=" * 60)
    print("Testing Ranker (Combining Results)")
    print("=" * 60)
    
    ranker = Ranker(local_weight=0.6, global_weight=0.4)
    
    query = test_queries[0]
    print(f"\n[Query] {query}")
    
    local_results = local_search.search(query, graph, chunks)
    global_results = global_search.search(query, graph, chunks)
    
    combined_results = ranker.combine_results(local_results, global_results, top_k=5)
    
    print(f"  ✓ Combined {len(combined_results)} results")
    print(f"    - Local results: {len(local_results)}")
    print(f"    - Global results: {len(global_results)}")
    
    if combined_results:
        print(f"\n  Top combined result:")
        top_result = combined_results[0]
        print(f"    Source: {top_result.get('source', 'unknown')}")
        print(f"    Score: {top_result.get('combined_score', 0):.4f}")
        print(f"    Text: {top_result.get('text', '')[:150]}...")
    
    print("\n" + "=" * 60)
    print("Task 3: Retrieval Implementation - COMPLETE ✓")
    print("=" * 60)
    
    return True


if __name__ == "__main__":
    success = test_task3()
    sys.exit(0 if success else 1)

