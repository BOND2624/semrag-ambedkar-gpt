"""
Test script for semantic chunking (Task 1).
"""

import sys
import os
import json
import yaml
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from chunking.pdf_loader import PDFLoader
from chunking.semantic_chunker import SemanticChunker
from chunking.buffer_merger import BufferMerger


def load_config():
    """Load configuration from config.yaml"""
    config_path = Path(__file__).parent.parent / "config.yaml"
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def test_task1():
    """Test Task 1: Data Preparation & Semantic Chunking"""
    print("=" * 60)
    print("Task 1: Testing Semantic Chunking")
    print("=" * 60)
    
    # Load config
    config = load_config()
    chunking_config = config['chunking']
    
    # Step 1: Load PDF
    print("\n[Step 1] Loading PDF...")
    pdf_path = Path(__file__).parent.parent / config['paths']['pdf_path']
    
    if not pdf_path.exists():
        print(f"ERROR: PDF not found at {pdf_path}")
        return False
    
    loader = PDFLoader(str(pdf_path))
    text = loader.load()
    print(f"✓ Loaded PDF: {len(text)} characters")
    
    # Step 2: Semantic Chunking
    print("\n[Step 2] Performing semantic chunking...")
    chunker = SemanticChunker(
        embedding_model=chunking_config['embedding_model'],
        max_chunk_tokens=chunking_config['max_chunk_tokens'],
        sub_chunk_tokens=chunking_config['sub_chunk_tokens'],
        sub_chunk_overlap=chunking_config['sub_chunk_overlap'],
        similarity_threshold=chunking_config['similarity_threshold'],
        min_chunk_size=chunking_config['min_chunk_size']
    )
    
    chunks = chunker.chunk_document(text)
    print(f"✓ Created {len(chunks)} semantic chunks")
    
    # Display statistics
    if chunks:
        avg_tokens = sum(c['tokens'] for c in chunks) / len(chunks)
        max_tokens = max(c['tokens'] for c in chunks)
        min_tokens = min(c['tokens'] for c in chunks)
        print(f"  - Average tokens per chunk: {avg_tokens:.1f}")
        print(f"  - Min tokens: {min_tokens}, Max tokens: {max_tokens}")
        
        # Show first chunk as example
        print(f"\n  Example chunk (first 200 chars):")
        print(f"  {chunks[0]['text'][:200]}...")
    
    # Step 3: Buffer Merging
    print("\n[Step 3] Applying buffer merging...")
    merger = BufferMerger(
        embedding_model=chunking_config['embedding_model'],
        buffer_size=chunking_config['buffer_size'],
        merge_threshold=0.75,
        max_chunk_tokens=chunking_config['max_chunk_tokens']
    )
    
    merged_chunks = merger.merge_chunks(chunks)
    print(f"✓ Merged into {len(merged_chunks)} chunks")
    
    # Display statistics after merging
    if merged_chunks:
        avg_tokens = sum(c['tokens'] for c in merged_chunks) / len(merged_chunks)
        max_tokens = max(c['tokens'] for c in merged_chunks)
        min_tokens = min(c['tokens'] for c in merged_chunks)
        print(f"  - Average tokens per chunk: {avg_tokens:.1f}")
        print(f"  - Min tokens: {min_tokens}, Max tokens: {max_tokens}")
    
    # Step 4: Save chunks
    print("\n[Step 4] Saving chunks...")
    chunks_path = Path(__file__).parent.parent / config['paths']['chunks_path']
    chunks_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Remove embeddings from saved chunks to reduce file size
    chunks_to_save = []
    for chunk in merged_chunks:
        chunk_copy = chunk.copy()
        chunk_copy.pop('embedding', None)  # Remove embedding for storage
        chunks_to_save.append(chunk_copy)
    
    with open(chunks_path, 'w', encoding='utf-8') as f:
        json.dump(chunks_to_save, f, indent=2, ensure_ascii=False)
    
    print(f"✓ Saved chunks to {chunks_path}")
    print(f"  - Total chunks: {len(chunks_to_save)}")
    
    print("\n" + "=" * 60)
    print("Task 1: Semantic Chunking - COMPLETE ✓")
    print("=" * 60)
    
    return True


if __name__ == "__main__":
    success = test_task1()
    sys.exit(0 if success else 1)

