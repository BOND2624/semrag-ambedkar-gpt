"""
Main Knowledge Graph Construction Pipeline.

Orchestrates entity extraction, graph building, community detection, and summarization.
"""

import logging
from typing import Dict, List, Optional
import networkx as nx
import pickle
from pathlib import Path

from .entity_extractor import EntityExtractor
from .graph_builder import GraphBuilder
from .community_detector import CommunityDetector
from .summarizer import CommunitySummarizer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class KnowledgeGraphBuilder:
    """
    Main class for building the complete knowledge graph.
    """
    
    def __init__(self, config: Dict):
        """
        Initialize knowledge graph builder with configuration.
        
        Args:
            config: Configuration dictionary
        """
        graph_config = config.get('graph', {})
        llm_config = config.get('llm', {})
        chunking_config = config.get('chunking', {})
        perf_config = config.get('performance', {})
        
        self.entity_extractor = EntityExtractor(
            model_name=graph_config.get('ner_model', 'en_core_web_sm'),
            min_entity_frequency=graph_config.get('min_entity_frequency', 2),
            num_workers=perf_config.get('num_workers', 4)
        )
        
        self.graph_builder = GraphBuilder(
            embedding_model=chunking_config.get('embedding_model', 'all-MiniLM-L6-v2')
        )
        
        self.community_detector = CommunityDetector(
            algorithm=graph_config.get('community_algorithm', 'leiden')
        )
        
        self.summarizer = CommunitySummarizer(
            model=llm_config.get('model', 'llama3:8b'),
            base_url=llm_config.get('base_url', 'http://localhost:11434')
        )
        
        self.graph: Optional[nx.Graph] = None
        self.communities: Optional[Dict[int, set]] = None
        self.community_summaries: Optional[Dict[int, str]] = None
    
    def build(self, chunks: List[Dict], generate_summaries: bool = True) -> nx.Graph:
        """
        Build complete knowledge graph from chunks.
        
        Args:
            chunks: List of chunk dictionaries
            generate_summaries: Whether to generate community summaries (requires LLM)
            
        Returns:
            NetworkX graph with communities and summaries
        """
        logger.info("=" * 60)
        logger.info("Building Knowledge Graph")
        logger.info("=" * 60)
        
        # Step 1: Extract entities
        logger.info("\n[Step 1] Extracting entities...")
        entities = self.entity_extractor.extract_entities_from_chunks(chunks)
        logger.info(f"✓ Extracted {len(entities)} unique entities")
        
        # Step 2: Extract relationships
        logger.info("\n[Step 2] Extracting relationships...")
        relationships = self.entity_extractor.extract_all_relationships(chunks, entities)
        logger.info(f"✓ Extracted {len(relationships)} unique relationships")
        
        # Step 3: Build graph
        logger.info("\n[Step 3] Building graph...")
        self.graph = self.graph_builder.build_graph(entities, relationships, chunks)
        stats = self.graph_builder.get_graph_stats()
        logger.info(f"✓ Graph built: {stats['num_nodes']} nodes, {stats['num_edges']} edges")
        logger.info(f"  - Density: {stats['density']:.4f}")
        logger.info(f"  - Connected components: {stats['num_connected_components']}")
        
        # Step 4: Detect communities
        logger.info("\n[Step 4] Detecting communities...")
        self.communities = self.community_detector.detect_communities(self.graph)
        self.community_detector.assign_communities_to_graph(self.graph, self.communities)
        logger.info(f"✓ Detected {len(self.communities)} communities")
        
        # Step 5: Generate community summaries (optional)
        if generate_summaries:
            logger.info("\n[Step 5] Generating community summaries...")
            try:
                self.community_summaries = self.summarizer.summarize_all_communities(
                    self.communities, chunks, self.graph
                )
                # Store summaries in graph
                self.graph.graph['community_summaries'] = self.community_summaries
                logger.info(f"✓ Generated {len(self.community_summaries)} summaries")
            except Exception as e:
                logger.warning(f"Failed to generate summaries: {e}")
                logger.info("Continuing without summaries...")
                self.community_summaries = {}
        else:
            logger.info("\n[Step 5] Skipping community summaries (generate_summaries=False)")
            self.community_summaries = {}
        
        logger.info("\n" + "=" * 60)
        logger.info("Knowledge Graph Construction Complete!")
        logger.info("=" * 60)
        
        return self.graph
    
    def save(self, filepath: str):
        """
        Save knowledge graph to file.
        
        Args:
            filepath: Path to save the graph
        """
        graph_data = {
            'graph': self.graph,
            'communities': self.communities,
            'community_summaries': self.community_summaries
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(graph_data, f)
        
        logger.info(f"Saved knowledge graph to {filepath}")
    
    def load(self, filepath: str):
        """
        Load knowledge graph from file.
        
        Args:
            filepath: Path to load the graph from
        """
        with open(filepath, 'rb') as f:
            graph_data = pickle.load(f)
        
        self.graph = graph_data['graph']
        self.communities = graph_data.get('communities', {})
        self.community_summaries = graph_data.get('community_summaries', {})
        
        logger.info(f"Loaded knowledge graph from {filepath}")

