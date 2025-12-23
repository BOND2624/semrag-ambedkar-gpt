"""
Local Graph RAG Search (Equation 4 from SemRAG Paper).

Equation 4: D_retrieved = Top_k({v ∈ V, g ∈ G | sim(v, Q+H) > τ_e ∧ sim(g, v) > τ_d})

Where:
- v = entity (vertex)
- g = chunk (graph node/document)
- Q = query
- H = history (optional)
- τ_e = entity similarity threshold
- τ_d = document similarity threshold
"""

import logging
from typing import List, Dict, Optional, Tuple
import numpy as np
from sentence_transformers import SentenceTransformer
import networkx as nx

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class LocalGraphRAGSearch:
    """
    Implements Local Graph RAG Search (Equation 4).
    
    Steps:
    1. Calculate similarity between query+history and entities
    2. Filter by threshold τ_e
    3. Find chunks related to those entities
    4. Filter by threshold τ_d
    5. Return top_k results
    """
    
    def __init__(
        self,
        embedding_model: str = "all-MiniLM-L6-v2",
        tau_e: float = 0.6,
        tau_d: float = 0.5,
        top_k: int = 5
    ):
        """
        Initialize local graph RAG search.
        
        Args:
            embedding_model: Sentence transformer model name
            tau_e: Entity similarity threshold (τ_e)
            tau_d: Document similarity threshold (τ_d)
            top_k: Number of top results to return
        """
        self.embedding_model = SentenceTransformer(embedding_model)
        self.tau_e = tau_e
        self.tau_d = tau_d
        self.top_k = top_k
        logger.info(f"Initialized LocalGraphRAGSearch (τ_e={tau_e}, τ_d={tau_d}, top_k={top_k})")
    
    def compute_similarity(self, embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """
        Compute cosine similarity between two embeddings.
        
        Args:
            embedding1: First embedding vector
            embedding2: Second embedding vector
            
        Returns:
            Cosine similarity score
        """
        dot_product = np.dot(embedding1, embedding2)
        norm1 = np.linalg.norm(embedding1)
        norm2 = np.linalg.norm(embedding2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return dot_product / (norm1 * norm2)
    
    def search(
        self,
        query: str,
        graph: nx.Graph,
        chunks: List[Dict],
        history: Optional[str] = None
    ) -> List[Dict]:
        """
        Perform local graph RAG search.
        
        Args:
            query: User query
            graph: Knowledge graph
            chunks: List of chunk dictionaries
            history: Optional conversation history
            
        Returns:
            List of retrieved chunks with scores
        """
        logger.info(f"Local search: query='{query[:50]}...', history={'present' if history else 'none'}")
        
        # Step 1: Create query+history embedding
        query_text = query
        if history:
            query_text = f"{history} {query}"
        
        query_embedding = self.embedding_model.encode(query_text)
        
        # Step 2: Calculate similarity between query and entities
        # Filter entities by threshold τ_e
        relevant_entities = []
        entity_scores = []
        
        for entity_text, node_data in graph.nodes(data=True):
            entity_embedding = np.array(node_data.get('embedding', []))
            
            if len(entity_embedding) == 0:
                continue
            
            similarity = self.compute_similarity(query_embedding, entity_embedding)
            
            if similarity >= self.tau_e:
                relevant_entities.append(entity_text)
                entity_scores.append((entity_text, similarity))
        
        logger.info(f"Found {len(relevant_entities)} entities above threshold τ_e={self.tau_e}")
        
        if not relevant_entities:
            logger.warning("No entities found above threshold, returning empty results")
            return []
        
        # Step 3: Find chunks related to relevant entities
        # Get chunk-entity mapping from graph
        chunk_entity_map = graph.graph.get('chunk_entity_map', {})
        
        # Create reverse mapping: entity -> chunks
        entity_chunks = {}
        for chunk_id, entities in chunk_entity_map.items():
            for entity in entities:
                if entity not in entity_chunks:
                    entity_chunks[entity] = []
                entity_chunks[entity].append(chunk_id)
        
        # Step 4: Get chunks for relevant entities and filter by τ_d
        chunk_scores = {}
        chunk_entity_matches = {}
        
        for entity_text, entity_score in entity_scores:
            if entity_text not in entity_chunks:
                continue
            
            # Get chunks containing this entity
            chunk_ids = entity_chunks[entity_text]
            
            for chunk_id in chunk_ids:
                if chunk_id >= len(chunks):
                    continue
                
                chunk = chunks[chunk_id]
                chunk_text = chunk.get('text', '')
                
                # Compute similarity between chunk and entity
                chunk_embedding = self.embedding_model.encode(chunk_text)
                entity_emb = np.array(graph.nodes[entity_text].get('embedding', []))
                
                if len(entity_emb) > 0:
                    chunk_entity_sim = self.compute_similarity(chunk_embedding, entity_emb)
                    
                    # Filter by threshold τ_d
                    if chunk_entity_sim >= self.tau_d:
                        # Also compute direct query-chunk similarity for better scoring
                        query_chunk_sim = self.compute_similarity(query_embedding, chunk_embedding)
                        
                        # Combined score: weighted combination of entity similarity, 
                        # chunk-entity similarity, and query-chunk similarity
                        # This ensures we capture both entity relevance and direct query relevance
                        combined_score = (
                            0.4 * entity_score +           # Entity-query similarity
                            0.3 * chunk_entity_sim +      # Chunk-entity similarity  
                            0.3 * query_chunk_sim         # Direct query-chunk similarity
                        )
                        
                        if chunk_id not in chunk_scores:
                            chunk_scores[chunk_id] = 0.0
                            chunk_entity_matches[chunk_id] = []
                        
                        # Take maximum score if chunk appears multiple times
                        chunk_scores[chunk_id] = max(chunk_scores[chunk_id], combined_score)
                        chunk_entity_matches[chunk_id].append(entity_text)
        
        # Step 5: Return top_k results
        sorted_chunks = sorted(
            chunk_scores.items(),
            key=lambda x: x[1],
            reverse=True
        )[:self.top_k]
        
        results = []
        for chunk_id, score in sorted_chunks:
            chunk = chunks[chunk_id].copy()
            chunk['retrieval_score'] = score
            chunk['matched_entities'] = chunk_entity_matches.get(chunk_id, [])
            chunk['retrieval_method'] = 'local'
            results.append(chunk)
        
        logger.info(f"Retrieved {len(results)} chunks via local search")
        return results

