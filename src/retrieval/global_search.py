"""
Global Graph RAG Search (Equation 5 from SemRAG Paper).

Equation 5: D_retrieved = Top_k( ⋃_{r ∈ R_Top-K(Q)} ⋃_{c_i ∈ C_r} (⋃_{p_j ∈ c_i} (p_j, score(p_j, Q))), score(p_j, Q))

Where:
- R_Top-K(Q) = Top-K communities relevant to query Q
- C_r = Chunks in community r
- p_j = Points (sentences/sub-chunks) within chunk c_i
- score(p_j, Q) = Similarity score between point and query
"""

import logging
from typing import List, Dict, Set, Tuple, Optional
import numpy as np
from sentence_transformers import SentenceTransformer
import networkx as nx

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class GlobalGraphRAGSearch:
    """
    Implements Global Graph RAG Search (Equation 5).
    
    Steps:
    1. Find top-K community reports relevant to query
    2. Extract chunks from those communities
    3. Score each point (sentence) within chunks
    4. Return top-K points based on scores
    """
    
    def __init__(
        self,
        embedding_model: str = "all-MiniLM-L6-v2",
        top_k_communities: int = 3,
        top_k_points: int = 5
    ):
        """
        Initialize global graph RAG search.
        
        Args:
            embedding_model: Sentence transformer model name
            top_k_communities: Number of top communities to retrieve
            top_k_points: Number of top points to return
        """
        self.embedding_model = SentenceTransformer(embedding_model)
        self.top_k_communities = top_k_communities
        self.top_k_points = top_k_points
        logger.info(f"Initialized GlobalGraphRAGSearch (top_k_communities={top_k_communities}, top_k_points={top_k_points})")
    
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
    
    def get_community_embedding(self, community_id: int, graph: nx.Graph) -> Optional[np.ndarray]:
        """
        Get embedding for a community (average of entity embeddings).
        
        Args:
            community_id: Community ID
            graph: Knowledge graph
            
        Returns:
            Community embedding or None
        """
        communities = graph.graph.get('communities', {})
        if community_id not in communities:
            return None
        
        entity_texts = communities[community_id]
        embeddings = []
        
        for entity_text in entity_texts:
            if entity_text in graph:
                entity_emb = graph.nodes[entity_text].get('embedding', [])
                if len(entity_emb) > 0:
                    embeddings.append(np.array(entity_emb))
        
        if not embeddings:
            return None
        
        # Average the embeddings
        return np.mean(embeddings, axis=0)
    
    def get_top_k_communities(self, query: str, graph: nx.Graph) -> List[Tuple[int, float]]:
        """
        Find top-K communities relevant to query.
        
        Args:
            query: User query
            graph: Knowledge graph
            
        Returns:
            List of (community_id, score) tuples
        """
        query_embedding = self.embedding_model.encode(query)
        
        communities = graph.graph.get('communities', {})
        if not communities:
            logger.warning("No communities found in graph")
            return []
        
        community_scores = []
        
        for comm_id, entities in communities.items():
            # Try to use community summary embedding if available
            summaries = graph.graph.get('community_summaries', {})
            if comm_id in summaries:
                summary_text = summaries[comm_id]
                comm_embedding = self.embedding_model.encode(summary_text)
            else:
                # Use average of entity embeddings
                comm_embedding = self.get_community_embedding(comm_id, graph)
                if comm_embedding is None:
                    continue
            
            similarity = self.compute_similarity(query_embedding, comm_embedding)
            community_scores.append((comm_id, similarity))
        
        # Sort by score and return top-K
        community_scores.sort(key=lambda x: x[1], reverse=True)
        return community_scores[:self.top_k_communities]
    
    def search(self, query: str, graph: nx.Graph, chunks: List[Dict]) -> List[Dict]:
        """
        Perform global graph RAG search.
        
        Args:
            query: User query
            graph: Knowledge graph
            chunks: List of chunk dictionaries
            
        Returns:
            List of retrieved points (sub-chunks/sentences) with scores
        """
        logger.info(f"Global search: query='{query[:50]}...'")
        
        # Step 1: Find top-K communities relevant to query
        top_communities = self.get_top_k_communities(query, graph)
        logger.info(f"Found {len(top_communities)} top communities")
        
        if not top_communities:
            logger.warning("No communities found, returning empty results")
            return []
        
        # Step 2: Extract chunks from those communities
        communities = graph.graph.get('communities', {})
        chunk_entity_map = graph.graph.get('chunk_entity_map', {})
        
        # Find chunks that contain entities from top communities
        relevant_chunk_ids = set()
        community_chunks = {}
        
        for comm_id, comm_score in top_communities:
            if comm_id not in communities:
                continue
            
            entities = communities[comm_id]
            comm_chunks = set()
            
            # Find chunks containing entities from this community
            for entity_text in entities:
                for chunk_id, chunk_entities in chunk_entity_map.items():
                    if entity_text in chunk_entities:
                        comm_chunks.add(chunk_id)
                        relevant_chunk_ids.add(chunk_id)
            
            community_chunks[comm_id] = comm_chunks
        
        logger.info(f"Found {len(relevant_chunk_ids)} chunks in top communities")
        
        # Step 3: Score each point (sentence) within chunks
        query_embedding = self.embedding_model.encode(query)
        point_scores = []
        
        for chunk_id in relevant_chunk_ids:
            if chunk_id >= len(chunks):
                continue
            
            chunk = chunks[chunk_id]
            chunk_text = chunk.get('text', '')
            
            # Split chunk into sentences (points)
            sentences = chunk.get('sentences', [])
            if not sentences:
                # Fallback: split by periods
                sentences = [s.strip() + '.' for s in chunk_text.split('.') if s.strip()]
            
            # Score each sentence
            for sent_idx, sentence in enumerate(sentences):
                if not sentence.strip():
                    continue
                
                sent_embedding = self.embedding_model.encode(sentence)
                score = self.compute_similarity(query_embedding, sent_embedding)
                
                point_scores.append({
                    'chunk_id': chunk_id,
                    'sentence_idx': sent_idx,
                    'text': sentence,
                    'score': score,
                    'chunk_text': chunk_text,
                    'retrieval_method': 'global'
                })
        
        # Step 4: Return top-K points based on scores
        point_scores.sort(key=lambda x: x['score'], reverse=True)
        top_points = point_scores[:self.top_k_points]
        
        logger.info(f"Retrieved {len(top_points)} points via global search")
        return top_points

