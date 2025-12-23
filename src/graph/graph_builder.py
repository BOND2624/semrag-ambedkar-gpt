"""
Knowledge Graph Builder.

Builds a NetworkX graph from entities and relationships,
and stores embeddings for retrieval.
"""

import logging
from typing import List, Dict, Optional
import networkx as nx
import numpy as np
from sentence_transformers import SentenceTransformer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class GraphBuilder:
    """
    Builds a knowledge graph from entities and relationships.
    """
    
    def __init__(self, embedding_model: str = "all-MiniLM-L6-v2"):
        """
        Initialize graph builder.
        
        Args:
            embedding_model: Sentence transformer model for entity embeddings
        """
        self.embedding_model = SentenceTransformer(embedding_model)
        self.graph = nx.Graph()
        logger.info("Initialized graph builder")
    
    def build_graph(
        self,
        entities: Dict[str, Dict],
        relationships: List[Dict],
        chunks: List[Dict]
    ) -> nx.Graph:
        """
        Build knowledge graph from entities and relationships.
        
        Args:
            entities: Dictionary of entities
            relationships: List of relationship dictionaries
            chunks: List of chunk dictionaries (for entity-chunk mapping)
            
        Returns:
            NetworkX graph with nodes (entities) and edges (relationships)
        """
        logger.info("Building knowledge graph...")
        
        self.graph = nx.Graph()
        
        # Add nodes (entities)
        logger.info(f"Adding {len(entities)} entity nodes...")
        for entity_text, entity_info in entities.items():
            # Generate embedding for entity
            embedding = self.embedding_model.encode(entity_text).tolist()
            
            self.graph.add_node(
                entity_text,
                label=entity_info['label'],
                frequency=entity_info['frequency'],
                chunk_ids=entity_info['chunk_ids'],
                embedding=embedding
            )
        
        # Add edges (relationships)
        logger.info(f"Adding {len(relationships)} relationship edges...")
        for rel in relationships:
            source = rel['source']
            target = rel['target']
            
            if source in self.graph and target in self.graph:
                self.graph.add_edge(
                    source,
                    target,
                    relationship=rel['relationship'],
                    weight=rel.get('weight', 1),
                    frequency=rel.get('frequency', 1)
                )
        
        # Store chunk-entity mappings
        self._map_chunks_to_entities(chunks, entities)
        
        logger.info(f"Graph built: {self.graph.number_of_nodes()} nodes, {self.graph.number_of_edges()} edges")
        return self.graph
    
    def _map_chunks_to_entities(self, chunks: List[Dict], entities: Dict[str, Dict]):
        """
        Create mapping from chunks to entities for retrieval.
        
        Args:
            chunks: List of chunk dictionaries
            entities: Dictionary of entities
        """
        # Store entity-chunk mapping in graph attributes
        chunk_entity_map = {}
        
        for chunk in chunks:
            chunk_id = chunk.get('chunk_id')
            chunk_entities = []
            
            for entity_text, entity_info in entities.items():
                if chunk_id in entity_info['chunk_ids']:
                    chunk_entities.append(entity_text)
            
            if chunk_entities:
                chunk_entity_map[chunk_id] = chunk_entities
        
        self.graph.graph['chunk_entity_map'] = chunk_entity_map
        logger.info(f"Mapped {len(chunk_entity_map)} chunks to entities")
    
    def get_entity_embedding(self, entity_text: str) -> Optional[np.ndarray]:
        """
        Get embedding for an entity.
        
        Args:
            entity_text: Entity text
            
        Returns:
            Entity embedding or None if entity not found
        """
        if entity_text in self.graph:
            return np.array(self.graph.nodes[entity_text].get('embedding'))
        return None
    
    def get_entity_neighbors(self, entity_text: str, max_neighbors: int = 10) -> List[str]:
        """
        Get neighboring entities in the graph.
        
        Args:
            entity_text: Entity text
            max_neighbors: Maximum number of neighbors to return
            
        Returns:
            List of neighboring entity texts
        """
        if entity_text not in self.graph:
            return []
        
        neighbors = list(self.graph.neighbors(entity_text))
        # Sort by edge weight if available
        neighbors_with_weights = [
            (neighbor, self.graph[entity_text][neighbor].get('weight', 1))
            for neighbor in neighbors
        ]
        neighbors_with_weights.sort(key=lambda x: x[1], reverse=True)
        
        return [n[0] for n in neighbors_with_weights[:max_neighbors]]
    
    def get_graph_stats(self) -> Dict:
        """
        Get statistics about the graph.
        
        Returns:
            Dictionary with graph statistics
        """
        return {
            'num_nodes': self.graph.number_of_nodes(),
            'num_edges': self.graph.number_of_edges(),
            'density': nx.density(self.graph),
            'num_connected_components': nx.number_connected_components(self.graph),
            'average_clustering': nx.average_clustering(self.graph) if self.graph.number_of_nodes() > 0 else 0
        }

