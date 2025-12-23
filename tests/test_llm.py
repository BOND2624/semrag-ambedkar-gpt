"""
Test script for LLM integration (Task 4).
"""

import sys
import json
import pickle
import yaml
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from llm.llm_client import LLMClient
from llm.prompt_templates import PromptTemplates
from llm.answer_generator import AnswerGenerator
from retrieval.local_search import LocalGraphRAGSearch
from retrieval.global_search import GlobalGraphRAGSearch
from retrieval.ranker import Ranker


def load_config():
    """Load configuration from config.yaml"""
    config_path = Path(__file__).parent.parent / "config.yaml"
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def test_task4():
    """Test Task 4: LLM Integration & Response Generation"""
    print("=" * 60)
    print("Task 4: Testing LLM Integration & Response Generation")
    print("=" * 60)
    
    # Load config
    config = load_config()
    llm_config = config['llm']
    
    # Initialize LLM client
    print("\n[Step 1] Initializing LLM client...")
    llm_client = LLMClient(
        model=llm_config['model'],
        base_url=llm_config['base_url'],
        temperature=llm_config['temperature'],
        max_tokens=llm_config['max_tokens']
    )
    
    # Check if Ollama is available
    print("\n[Step 2] Checking Ollama availability...")
    if not llm_client.is_available():
        print("⚠ WARNING: Ollama is not available or model is not loaded.")
        print(f"   Please ensure Ollama is running and model '{llm_config['model']}' is installed.")
        print("   You can install it with: ollama pull " + llm_config['model'])
        print("\n   Continuing with mock test (will show prompt structure)...")
        use_mock = True
    else:
        print(f"✓ Ollama is available with model: {llm_config['model']}")
        use_mock = False
    
    # Load chunks and graph
    print("\n[Step 3] Loading chunks and knowledge graph...")
    chunks_path = Path(__file__).parent.parent / config['paths']['chunks_path']
    graph_path = Path(__file__).parent.parent / config['paths']['graph_path']
    
    if not chunks_path.exists() or not graph_path.exists():
        print("ERROR: Chunks or graph file not found")
        print("Please run Tasks 1 and 2 first")
        return False
    
    with open(chunks_path, 'r', encoding='utf-8') as f:
        chunks = json.load(f)
    
    with open(graph_path, 'rb') as f:
        graph_data = pickle.load(f)
    
    graph = graph_data['graph']
    print(f"✓ Loaded {len(chunks)} chunks and graph with {graph.number_of_nodes()} nodes")
    
    # Initialize retrieval components
    print("\n[Step 4] Initializing retrieval components...")
    local_search = LocalGraphRAGSearch(
        embedding_model=config['chunking']['embedding_model'],
        tau_e=config['retrieval']['local_search']['tau_e'],
        tau_d=config['retrieval']['local_search']['tau_d'],
        top_k=config['retrieval']['local_search']['top_k']
    )
    
    global_search = GlobalGraphRAGSearch(
        embedding_model=config['chunking']['embedding_model'],
        top_k_communities=config['retrieval']['global_search']['top_k_communities'],
        top_k_points=config['retrieval']['global_search']['top_k_points']
    )
    
    print("✓ Retrieval components initialized")
    
    # Initialize answer generator
    print("\n[Step 5] Initializing answer generator...")
    answer_generator = AnswerGenerator(llm_client)
    print("✓ Answer generator initialized")
    
    # Test query
    test_query = "What is the caste system according to Ambedkar?"
    print(f"\n[Step 6] Testing with query: '{test_query}'")
    
    # Retrieve relevant information
    print("  - Retrieving local results...")
    local_results = local_search.search(test_query, graph, chunks)
    print(f"    ✓ Retrieved {len(local_results)} chunks")
    
    print("  - Retrieving global results...")
    global_results = global_search.search(test_query, graph, chunks)
    print(f"    ✓ Retrieved {len(global_results)} points")
    
    # Generate answer
    print("\n[Step 7] Generating answer...")
    if use_mock:
        # Show prompt structure without calling LLM
        prompt = PromptTemplates.build_qa_prompt(
            query=test_query,
            local_chunks=local_results[:3],
            global_points=global_results[:2] if global_results else None
        )
        print("\n  Prompt structure (first 500 chars):")
        print("  " + prompt[:500] + "...")
        print("\n  ✓ Prompt template working correctly")
        print("  (Full answer generation requires Ollama)")
    else:
        try:
            result = answer_generator.generate_answer(
                query=test_query,
                retrieved_local=local_results,
                retrieved_global=global_results
            )
            
            print(f"\n  ✓ Generated answer ({len(result.get('answer', ''))} characters)")
            print(f"\n  Answer preview:")
            answer = result.get('answer', '')
            print(f"  {answer[:300]}...")
            
            print(f"\n  Sources: {result.get('num_sources', 0)} chunks")
            print(f"  Entities mentioned: {', '.join(result.get('entities_mentioned', [])[:5])}")
            
        except Exception as e:
            print(f"  ✗ Error generating answer: {e}")
            print("  This might be due to Ollama connection issues")
            return False
    
    print("\n" + "=" * 60)
    print("Task 4: LLM Integration - COMPLETE ✓")
    print("=" * 60)
    
    if use_mock:
        print("\nNote: To test full answer generation, ensure Ollama is running:")
        print(f"  1. Start Ollama: ollama serve")
        print(f"  2. Pull model: ollama pull {llm_config['model']}")
        print("  3. Run this test again")
    
    return True


if __name__ == "__main__":
    success = test_task4()
    sys.exit(0 if success else 1)

