"""Quick script to explore chunks and find good questions."""

import json
from pathlib import Path

chunks_path = Path(__file__).parent / "data/processed/chunks.json"

with open(chunks_path, 'r', encoding='utf-8') as f:
    chunks = json.load(f)

print(f"Total chunks: {len(chunks)}\n")
print("Sample chunks with interesting content:\n")

# Look for chunks with key topics
keywords = ['religion', 'Buddhism', 'Hinduism', 'constitution', 'rights', 'equality', 
            'education', 'women', 'untouchable', 'annihilation', 'reform']

for i, chunk in enumerate(chunks[100:300], 100):
    text = chunk.get('text', '').lower()
    if any(keyword in text for keyword in keywords):
        print(f"Chunk {i}: {chunk.get('text', '')[:200]}...")
        print()

