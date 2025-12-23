"""
Buffer Merger for preserving contextual continuity in semantic chunks.

This module implements buffer merging to combine adjacent chunks that are
semantically related, preserving context across chunk boundaries.
"""

import logging
from typing import List, Dict
import numpy as np
from sentence_transformers import SentenceTransformer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BufferMerger:
    """
    Merges adjacent chunks using a buffer strategy to preserve contextual continuity.
    
    The buffer merging strategy:
    1. For each chunk, consider adjacent chunks within buffer_size
    2. Calculate similarity between current chunk and buffer chunks
    3. Merge chunks if similarity exceeds threshold
    4. Ensure merged chunks don't exceed token limits
    """
    
    def __init__(
        self,
        embedding_model: str = "all-MiniLM-L6-v2",
        buffer_size: int = 2,
        merge_threshold: float = 0.75,
        max_chunk_tokens: int = 1024
    ):
        """
        Initialize the buffer merger.
        
        Args:
            embedding_model: Name of the sentence transformer model
            buffer_size: Number of adjacent chunks to consider for merging
            merge_threshold: Similarity threshold for merging chunks
            max_chunk_tokens: Maximum tokens in a merged chunk
        """
        self.embedding_model = SentenceTransformer(embedding_model)
        self.buffer_size = buffer_size
        self.merge_threshold = merge_threshold
        self.max_chunk_tokens = max_chunk_tokens
    
    def count_tokens(self, text: str) -> int:
        """Count tokens in text (approximate)."""
        return len(text) // 4
    
    def merge_chunks(self, chunks: List[Dict]) -> List[Dict]:
        """
        Merge chunks using buffer strategy.
        
        Args:
            chunks: List of chunk dictionaries
            
        Returns:
            List of merged chunks
        """
        if len(chunks) <= 1:
            return chunks
        
        logger.info(f"Merging {len(chunks)} chunks with buffer_size={self.buffer_size}")
        
        # Generate embeddings for all chunks if not present
        for chunk in chunks:
            if 'embedding' not in chunk:
                chunk['embedding'] = self.embedding_model.encode(chunk['text']).tolist()
        
        merged_chunks = []
        i = 0
        
        while i < len(chunks):
            current_chunk = chunks[i].copy()
            merge_candidates = []
            
            # Look ahead within buffer_size
            for j in range(1, min(self.buffer_size + 1, len(chunks) - i)):
                candidate_idx = i + j
                if candidate_idx >= len(chunks):
                    break
                
                candidate_chunk = chunks[candidate_idx]
                
                # Calculate similarity
                current_emb = np.array(current_chunk['embedding'])
                candidate_emb = np.array(candidate_chunk['embedding'])
                
                similarity = np.dot(current_emb, candidate_emb) / (
                    np.linalg.norm(current_emb) * np.linalg.norm(candidate_emb)
                )
                
                # Check if merging would exceed token limit
                merged_text = current_chunk['text'] + ' ' + candidate_chunk['text']
                merged_tokens = self.count_tokens(merged_text)
                
                if similarity >= self.merge_threshold and merged_tokens <= self.max_chunk_tokens:
                    merge_candidates.append((candidate_idx, candidate_chunk, similarity))
            
            # Merge with all qualifying candidates
            if merge_candidates:
                # Sort by similarity (highest first)
                merge_candidates.sort(key=lambda x: x[2], reverse=True)
                
                for candidate_idx, candidate_chunk, _ in merge_candidates:
                    # Check if still within token limit
                    merged_text = current_chunk['text'] + ' ' + candidate_chunk['text']
                    merged_tokens = self.count_tokens(merged_text)
                    
                    if merged_tokens <= self.max_chunk_tokens:
                        # Merge chunks
                        current_chunk['text'] = merged_text
                        current_chunk['tokens'] = merged_tokens
                        current_chunk['end_idx'] = candidate_chunk.get('end_idx', current_chunk.get('end_idx', 0))
                        
                        # Merge sentences
                        if 'sentences' in current_chunk and 'sentences' in candidate_chunk:
                            current_chunk['sentences'].extend(candidate_chunk['sentences'])
                        
                        # Update embedding
                        current_chunk['embedding'] = self.embedding_model.encode(
                            current_chunk['text']
                        ).tolist()
            
            merged_chunks.append(current_chunk)
            
            # Skip merged chunks
            if merge_candidates:
                i += len(merge_candidates) + 1
            else:
                i += 1
        
        logger.info(f"Merged into {len(merged_chunks)} chunks")
        return merged_chunks

