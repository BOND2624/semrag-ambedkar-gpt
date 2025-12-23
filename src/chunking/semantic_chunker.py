"""
Semantic Chunking Implementation (Algorithm 1 from SemRAG Paper)

This module implements semantic chunking using cosine similarity of sentence embeddings
to group sentences into semantically coherent chunks.
"""

import re
import logging
from typing import List, Dict, Tuple, Optional
import numpy as np
from sentence_transformers import SentenceTransformer
import tiktoken
import torch

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SemanticChunker:
    """
    Implements Algorithm 1: Semantic Chunking via LLM Embedding and Cosine Similarity.
    
    Exact implementation of Algorithm 1 from SemRAG paper:
    1. Split(d) → S (sentences)
    2. BufferMerge(S, b) → Ŝ (merged segments with context)
    3. Embed(ŝi) → zi (LLM embeddings for merged segments)
    4. di ← 1 - cos(zi, zi+1) (cosine distance)
    5. if di < θ then Append ŝi to c; else finalize chunk
    6. if Tokens(c) > Tmax then SplitWithOverlap(c)
    
    Uses local embedding model: all-MiniLM-L6-v2 from SentenceTransformers
    """
    
    def __init__(
        self,
        embedding_model: str = "all-MiniLM-L6-v2",
        max_chunk_tokens: int = 1024,
        sub_chunk_tokens: int = 128,
        sub_chunk_overlap: int = 32,
        similarity_threshold: float = 0.7,
        min_chunk_size: int = 50,
        batch_size: int = 64,
        use_gpu: bool = True
    ):
        """
        Initialize the semantic chunker.
        
        Args:
            embedding_model: Name of the sentence transformer model
            max_chunk_tokens: Maximum tokens per chunk
            sub_chunk_tokens: Size of sub-chunks
            sub_chunk_overlap: Overlap between sub-chunks
            similarity_threshold: Cosine similarity threshold for chunking
            min_chunk_size: Minimum chunk size in characters
            batch_size: Batch size for embedding generation
            use_gpu: Whether to use GPU if available
        """
        # Determine device
        device = 'cuda' if use_gpu and torch.cuda.is_available() else 'cpu'
        logger.info(f"Using device: {device} for embeddings")
        
        self.embedding_model = SentenceTransformer(embedding_model, device=device)
        self.max_chunk_tokens = max_chunk_tokens
        self.sub_chunk_tokens = sub_chunk_tokens
        self.sub_chunk_overlap = sub_chunk_overlap
        self.similarity_threshold = similarity_threshold
        self.min_chunk_size = min_chunk_size
        self.batch_size = batch_size
        
        # Initialize tokenizer for counting tokens
        try:
            self.tokenizer = tiktoken.get_encoding("cl100k_base")
        except:
            logger.warning("Could not load tiktoken, using approximate token counting")
            self.tokenizer = None
    
    def count_tokens(self, text: str) -> int:
        """Count tokens in text."""
        if self.tokenizer:
            return len(self.tokenizer.encode(text))
        # Approximate: 1 token ≈ 4 characters
        return len(text) // 4
    
    def split_into_sentences(self, text: str) -> List[str]:
        """
        Split text into sentences using regex.
        
        Args:
            text: Input text
            
        Returns:
            List of sentences
        """
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text.strip())
        
        # Split on sentence boundaries
        # Pattern: . ! ? followed by space and capital letter or end of string
        sentence_pattern = r'(?<=[.!?])\s+(?=[A-Z])|(?<=[.!?])(?=\n)'
        sentences = re.split(sentence_pattern, text)
        
        # Filter out empty sentences
        sentences = [s.strip() for s in sentences if s.strip()]
        
        return sentences
    
    def compute_similarities(self, sentences: List[str]) -> np.ndarray:
        """
        Compute cosine similarity matrix between consecutive sentences.
        
        Args:
            sentences: List of sentences
            
        Returns:
            Array of similarities between consecutive sentences
        """
        if len(sentences) < 2:
            return np.array([])
        
        # Generate embeddings for all sentences
        logger.info(f"Generating embeddings for {len(sentences)} sentences...")
        embeddings = self.embedding_model.encode(sentences, show_progress_bar=True)
        
        # Compute cosine similarities between consecutive sentences
        similarities = []
        for i in range(len(embeddings) - 1):
            sim = np.dot(embeddings[i], embeddings[i + 1]) / (
                np.linalg.norm(embeddings[i]) * np.linalg.norm(embeddings[i + 1])
            )
            similarities.append(sim)
        
        return np.array(similarities)
    
    def create_semantic_chunks(
        self, 
        sentences: List[str], 
        similarities: np.ndarray
    ) -> List[Dict]:
        """
        Create semantic chunks based on similarity thresholds.
        
        Args:
            sentences: List of sentences
            similarities: Array of similarities between consecutive sentences
            
        Returns:
            List of chunk dictionaries with text, start_idx, end_idx, tokens
        """
        if len(sentences) == 0:
            return []
        
        chunks = []
        current_chunk = [sentences[0]]
        current_start = 0
        
        for i in range(len(similarities)):
            # If similarity is above threshold, continue current chunk
            if similarities[i] >= self.similarity_threshold:
                current_chunk.append(sentences[i + 1])
            else:
                # Similarity dropped, finalize current chunk
                chunk_text = ' '.join(current_chunk)
                token_count = self.count_tokens(chunk_text)
                
                # If chunk exceeds max tokens, split it
                if token_count > self.max_chunk_tokens:
                    sub_chunks = self._split_large_chunk(current_chunk)
                    chunks.extend(sub_chunks)
                else:
                    if len(chunk_text) >= self.min_chunk_size:
                        chunks.append({
                            'text': chunk_text,
                            'start_idx': current_start,
                            'end_idx': current_start + len(current_chunk) - 1,
                            'tokens': token_count,
                            'sentences': current_chunk.copy()
                        })
                
                # Start new chunk
                current_chunk = [sentences[i + 1]]
                current_start = i + 1
        
        # Add final chunk
        if current_chunk:
            chunk_text = ' '.join(current_chunk)
            token_count = self.count_tokens(chunk_text)
            
            if token_count > self.max_chunk_tokens:
                sub_chunks = self._split_large_chunk(current_chunk)
                chunks.extend(sub_chunks)
            else:
                if len(chunk_text) >= self.min_chunk_size:
                    chunks.append({
                        'text': chunk_text,
                        'start_idx': current_start,
                        'end_idx': current_start + len(current_chunk) - 1,
                        'tokens': token_count,
                        'sentences': current_chunk.copy()
                    })
        
        return chunks
    
    def _split_large_chunk(self, sentences: List[str]) -> List[Dict]:
        """
        Split a large chunk into sub-chunks of ~128 tokens with overlap.
        
        Args:
            sentences: List of sentences in the chunk
            
        Returns:
            List of sub-chunk dictionaries
        """
        sub_chunks = []
        current_sub_chunk = []
        current_tokens = 0
        chunk_idx = 0
        
        for sentence in sentences:
            sentence_tokens = self.count_tokens(sentence)
            
            if current_tokens + sentence_tokens > self.sub_chunk_tokens and current_sub_chunk:
                # Finalize current sub-chunk
                chunk_text = ' '.join(current_sub_chunk)
                sub_chunks.append({
                    'text': chunk_text,
                    'tokens': current_tokens,
                    'sentences': current_sub_chunk.copy(),
                    'is_sub_chunk': True,
                    'chunk_idx': chunk_idx
                })
                chunk_idx += 1
                
                # Start new sub-chunk with overlap
                # Keep last few sentences for overlap
                overlap_sentences = []
                overlap_tokens = 0
                for s in reversed(current_sub_chunk):
                    s_tokens = self.count_tokens(s)
                    if overlap_tokens + s_tokens <= self.sub_chunk_overlap:
                        overlap_sentences.insert(0, s)
                        overlap_tokens += s_tokens
                    else:
                        break
                
                current_sub_chunk = overlap_sentences + [sentence]
                current_tokens = overlap_tokens + sentence_tokens
            else:
                current_sub_chunk.append(sentence)
                current_tokens += sentence_tokens
        
        # Add final sub-chunk
        if current_sub_chunk:
            chunk_text = ' '.join(current_sub_chunk)
            sub_chunks.append({
                'text': chunk_text,
                'tokens': current_tokens,
                'sentences': current_sub_chunk.copy(),
                'is_sub_chunk': True,
                'chunk_idx': chunk_idx
            })
        
        return sub_chunks
    
    def buffer_merge_sentences(self, sentences: List[str], buffer_size: int) -> List[str]:
        """
        Buffer merge sentences to create overlapping segments (Algorithm 1, Step 3).
        
        This implements: Ŝ ← BufferMerge(S, b)
        Creates merged segments where each segment includes the current sentence
        plus buffer_size sentences before and after for context.
        
        Args:
            sentences: List of sentences
            buffer_size: Number of sentences to include in buffer
            
        Returns:
            List of merged sentence segments
        """
        if buffer_size == 0:
            return sentences
        
        merged_segments = []
        for i in range(len(sentences)):
            # Include sentences from max(0, i-buffer_size) to min(len, i+buffer_size+1)
            start_idx = max(0, i - buffer_size)
            end_idx = min(len(sentences), i + buffer_size + 1)
            
            # Merge sentences in this window
            merged_text = ' '.join(sentences[start_idx:end_idx])
            merged_segments.append(merged_text)
        
        return merged_segments
    
    def chunk_document(self, text: str, buffer_size: int = 2) -> List[Dict]:
        """
        Main method to chunk a document semantically (Algorithm 1).
        
        Implements Algorithm 1 exactly:
        1. Split(d) → S (sentences)
        2. BufferMerge(S, b) → Ŝ (merged segments)
        3. Embed(ŝi) → zi (embeddings)
        4. di ← 1 - cos(zi, zi+1) (cosine distance)
        5. Build chunks based on di < θ
        6. SplitWithOverlap if Tokens(c) > Tmax
        
        Args:
            text: Input document text
            buffer_size: Buffer size for contextual merging (default: 2)
            
        Returns:
            List of chunk dictionaries
        """
        logger.info("Starting semantic chunking (Algorithm 1)...")
        
        # Step 1: Split into sentences (Algorithm 1, Step 2)
        sentences = self.split_into_sentences(text)
        logger.info(f"Split into {len(sentences)} sentences")
        
        if len(sentences) == 0:
            logger.warning("No sentences found in document")
            return []
        
        # Step 2: Buffer merge sentences (Algorithm 1, Step 3)
        # Ŝ ← BufferMerge(S, b) // Contextual merging
        merged_segments = self.buffer_merge_sentences(sentences, buffer_size)
        logger.info(f"Buffer merged into {len(merged_segments)} segments (buffer_size={buffer_size})")
        
        # Step 3: Generate embeddings for merged segments (Algorithm 1, Step 4)
        # Z ← {zi = Embed(ŝi)}
        logger.info(f"Generating embeddings for {len(merged_segments)} merged segments (batch_size={self.batch_size})...")
        # Use batch processing for better performance
        embeddings = self.embedding_model.encode(
            merged_segments, 
            batch_size=self.batch_size,
            show_progress_bar=True,
            convert_to_numpy=True
        )
        
        # Step 4: Calculate cosine distances (Algorithm 1, Step 6)
        # di ← 1 - cos(zi, zi+1) // Cosine distance
        distances = []
        for i in range(len(embeddings) - 1):
            cos_sim = np.dot(embeddings[i], embeddings[i + 1]) / (
                np.linalg.norm(embeddings[i]) * np.linalg.norm(embeddings[i + 1])
            )
            distance = 1 - cos_sim  # Cosine distance
            distances.append(distance)
        
        distances = np.array(distances)
        
        # Step 5: Build chunks based on distance threshold (Algorithm 1, Steps 8-12)
        # if di < θ then Append ŝi to c; else Cd ← Cd ∪ {c}; c ← [];
        chunks = []
        current_chunk_segments = [merged_segments[0]]
        current_start_idx = 0
        
        for i in range(len(distances)):
            if distances[i] < (1 - self.similarity_threshold):  # di < θ (using similarity threshold)
                # Continue current chunk
                current_chunk_segments.append(merged_segments[i + 1])
            else:
                # Finalize current chunk
                chunk_text = ' '.join(current_chunk_segments)
                token_count = self.count_tokens(chunk_text)
                
                # Step 6: Split if exceeds token limit (Algorithm 1, Steps 13-15)
                if token_count > self.max_chunk_tokens:
                    # Split with overlap
                    sub_chunks = self._split_large_chunk(
                        self.split_into_sentences(chunk_text)
                    )
                    chunks.extend(sub_chunks)
                else:
                    if len(chunk_text) >= self.min_chunk_size:
                        chunks.append({
                            'text': chunk_text,
                            'start_idx': current_start_idx,
                            'end_idx': current_start_idx + len(current_chunk_segments) - 1,
                            'tokens': token_count,
                            'sentences': self.split_into_sentences(chunk_text)
                        })
                
                # Start new chunk
                current_chunk_segments = [merged_segments[i + 1]]
                current_start_idx = i + 1
        
        # Add final chunk
        if current_chunk_segments:
            chunk_text = ' '.join(current_chunk_segments)
            token_count = self.count_tokens(chunk_text)
            
            if token_count > self.max_chunk_tokens:
                sub_chunks = self._split_large_chunk(
                    self.split_into_sentences(chunk_text)
                )
                chunks.extend(sub_chunks)
            else:
                if len(chunk_text) >= self.min_chunk_size:
                    chunks.append({
                        'text': chunk_text,
                        'start_idx': current_start_idx,
                        'end_idx': current_start_idx + len(current_chunk_segments) - 1,
                        'tokens': token_count,
                        'sentences': self.split_into_sentences(chunk_text)
                    })
        
        logger.info(f"Created {len(chunks)} semantic chunks")
        
        # Step 7: Add metadata and embeddings
        # OPTIMIZATION: Batch generate embeddings for final chunks instead of one-by-one
        chunk_texts = [chunk['text'] for chunk in chunks]
        logger.info(f"Generating embeddings for {len(chunk_texts)} final chunks (batch_size={self.batch_size})...")
        chunk_embeddings = self.embedding_model.encode(
            chunk_texts,
            batch_size=self.batch_size,
            show_progress_bar=True,
            convert_to_numpy=True
        )
        
        for i, chunk in enumerate(chunks):
            chunk['chunk_id'] = i
            chunk['embedding'] = chunk_embeddings[i].tolist()
        
        return chunks

