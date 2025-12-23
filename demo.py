"""
Demo script for SemRAG Q&A System.

This script demonstrates the complete SemRAG pipeline for answering questions
about Dr. B.R. Ambedkar's works.
"""

import sys
from pathlib import Path

# Add src to path
src_path = Path(__file__).parent / "src"
sys.path.insert(0, str(src_path))

from pipeline.semrag_pipeline import SemRAGPipeline


def main():
    """Main demo function."""
    print("=" * 70)
    print("SemRAG: Semantic Retrieval Augmented Generation System")
    print("Based on Ambedkar's Works")
    print("=" * 70)
    print()
    
    # Initialize pipeline
    print("[1/4] Initializing SemRAG Pipeline...")
    pipeline = SemRAGPipeline()
    print("✓ Pipeline initialized")
    print()
    
    # Process documents (will load from cache if available)
    print("[2/4] Processing documents...")
    try:
        pipeline.process_documents(force_reprocess=False)
        print("✓ Documents processed")
    except FileNotFoundError as e:
        print(f"✗ Error: {e}")
        print("Please ensure the PDF file exists at the path specified in config.yaml")
        return
    except Exception as e:
        print(f"✗ Error processing documents: {e}")
        return
    print()
    
    # Check if ready
    if not pipeline.is_ready():
        print("✗ Pipeline not ready. Please check the error messages above.")
        return
    
    print("[3/4] System ready for queries!")
    print()
    
    # Demo queries - based on key themes in Ambedkar's works
    demo_queries = [
        "What is the caste system according to Ambedkar?",
        "What are Ambedkar's views on democracy?",
        "Explain Ambedkar's concept of social justice.",
        "What are Ambedkar's views on the annihilation of caste?",
        "What does Ambedkar say about untouchability?",
        "What are Ambedkar's thoughts on religion and conversion to Buddhism?",
        "What are Ambedkar's views on women's rights and equality?",
        "What does Ambedkar say about education and its importance?"
    ]
    
    print("[4/4] Running demo queries...")
    print()
    
    # Collect all Q&A pairs for display at the end
    qa_results = []
    
    for i, query in enumerate(demo_queries, 1):
        print(f"\n{'=' * 70}")
        print(f"Query {i}/{len(demo_queries)}: {query}")
        print('=' * 70)
        print("Processing...")
        
        try:
            result = pipeline.query(query, use_global=True)
            
            # Store for later display
            qa_results.append({
                'query': query,
                'answer': result.get('answer', 'No answer generated.'),
                'sources': result.get('sources', []),
                'num_sources': len(result.get('sources', [])),
                'entities': result.get('entities_mentioned', []),
                'local_results': result.get('num_local_results', 0),
                'global_results': result.get('num_global_results', 0),
                'error': None
            })
            
            print("✓ Answer generated")
            
        except Exception as e:
            print(f"✗ Error processing query: {e}")
            import traceback
            traceback.print_exc()
            
            # Store error for later display
            qa_results.append({
                'query': query,
                'answer': f"Error: {str(e)}",
                'sources': [],
                'num_sources': 0,
                'entities': [],
                'local_results': 0,
                'global_results': 0,
                'error': str(e)
            })
    
    # Display all Q&A at the end
    print("\n" + "=" * 70)
    print("=" * 70)
    print("COMPLETE Q&A SUMMARY")
    print("=" * 70)
    print("=" * 70)
    print()
    
    for i, qa in enumerate(qa_results, 1):
        print(f"\n{'=' * 70}")
        print(f"QUESTION {i}: {qa['query']}")
        print('=' * 70)
        
        print(f"\nANSWER:")
        print("-" * 70)
        print(qa['answer'])
        print("-" * 70)
        
        # Show detailed source information
        sources = qa['sources']
        print(f"\nSources: {qa['num_sources']} chunks")
        
        if sources:
            print("\nSource Details:")
            for j, source in enumerate(sources[:5], 1):
                source_type = source.get('source_type', 'unknown')
                chunk_id = source.get('chunk_id', 'N/A')
                score = source.get('score', 0.0)
                preview = source.get('text_preview', '')[:80]
                print(f"  [{j}] {source_type.upper()} - Chunk {chunk_id} (score: {score:.3f})")
                print(f"      Preview: {preview}...")
        
        if qa['entities']:
            print(f"\nEntities mentioned: {', '.join(qa['entities'][:8])}")
        
        print(f"\nRetrieval Stats:")
        print(f"  - Local results: {qa['local_results']}")
        print(f"  - Global results: {qa['global_results']}")
        
        if qa['error']:
            print(f"\n⚠ Error occurred: {qa['error']}")
        
        print()
    
    print("=" * 70)
    print("=" * 70)
    print("Demo complete!")
    print("=" * 70)
    print("=" * 70)
    
    # Interactive mode
    print("\nEntering interactive mode. Type 'quit' or 'exit' to stop.")
    print()
    
    while True:
        try:
            question = input("Your question: ").strip()
            
            if question.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break
            
            if not question:
                continue
            
            result = pipeline.query(question, use_global=True)
            
            print(f"\nAnswer:")
            print("-" * 70)
            # Show full answer
            answer = result.get('answer', 'No answer generated.')
            print(answer)
            print("-" * 70)
            
            # Show source info
            sources = result.get('sources', [])
            if sources:
                print(f"\nSources ({len(sources)} chunks):")
                for i, source in enumerate(sources[:3], 1):
                    print(f"  [{i}] Chunk {source.get('chunk_id', 'N/A')} ({source.get('source_type', 'unknown')})")
            
            print()
            
        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            print(f"Error: {e}")
            print()


if __name__ == "__main__":
    main()

