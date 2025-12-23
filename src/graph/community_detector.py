"""
Community Detection using Leiden or Louvain algorithms.

Groups related entities into communities for global RAG search.
"""

import logging
from typing import Dict, List, Set
import networkx as nx

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CommunityDetector:
    """
    Detects communities in the knowledge graph using Leiden or Louvain algorithm.
    """
    
    def __init__(self, algorithm: str = "leiden"):
        """
        Initialize community detector.
        
        Args:
            algorithm: 'leiden' or 'louvain'
        """
        self.algorithm = algorithm.lower()
        if self.algorithm not in ['leiden', 'louvain']:
            raise ValueError(f"Algorithm must be 'leiden' or 'louvain', got '{algorithm}'")
        
        logger.info(f"Initialized community detector with {self.algorithm} algorithm")
    
    def detect_communities(self, graph: nx.Graph) -> Dict[int, Set[str]]:
        """
        Detect communities in the graph.
        
        Args:
            graph: NetworkX graph
            
        Returns:
            Dictionary mapping community_id to set of entity texts
        """
        logger.info(f"Detecting communities using {self.algorithm} algorithm...")
        
        if self.algorithm == "leiden":
            communities = self._leiden_communities(graph)
        else:  # louvain
            communities = self._louvain_communities(graph)
        
        # Convert to dictionary format
        community_dict = {}
        for comm_id, nodes in enumerate(communities):
            community_dict[comm_id] = set(nodes)
        
        logger.info(f"Detected {len(community_dict)} communities")
        return community_dict
    
    def _leiden_communities(self, graph: nx.Graph) -> List[List[str]]:
        """
        Detect communities using Leiden algorithm.
        
        Args:
            graph: NetworkX graph
            
        Returns:
            List of communities (each community is a list of node names)
        """
        try:
            import leidenalg
            import igraph as ig
        except ImportError:
            logger.warning("leidenalg or igraph not installed, falling back to Louvain")
            return self._louvain_communities(graph)
        
        # Convert NetworkX graph to igraph
        edges = [(u, v) for u, v in graph.edges()]
        if not edges:
            return [[node] for node in graph.nodes()]
        
        g_ig = ig.Graph(edges, directed=False)
        g_ig.vs['name'] = list(graph.nodes())
        
        # Add edge weights if available
        if any('weight' in graph[u][v] for u, v in graph.edges()):
            weights = [graph[u][v].get('weight', 1.0) for u, v in edges]
            g_ig.es['weight'] = weights
        
        # Run Leiden algorithm
        partition = leidenalg.find_partition(
            g_ig,
            leidenalg.ModularityVertexPartition,
            weights='weight' if 'weight' in g_ig.es.attributes() else None
        )
        
        # Convert back to list of communities
        communities = []
        for comm in partition:
            community_nodes = [g_ig.vs[i]['name'] for i in comm]
            communities.append(community_nodes)
        
        return communities
    
    def _louvain_communities(self, graph: nx.Graph) -> List[List[str]]:
        """
        Detect communities using Louvain algorithm.
        
        Args:
            graph: NetworkX graph
            
        Returns:
            List of communities (each community is a list of node names)
        """
        try:
            import community.community_louvain as community_louvain
        except ImportError:
            logger.warning("python-louvain not installed, using NetworkX greedy_modularity")
            return self._networkx_communities(graph)
        
        # Convert graph to undirected if needed
        if graph.is_directed():
            graph = graph.to_undirected()
        
        # Run Louvain algorithm
        partition = community_louvain.best_partition(graph, weight='weight')
        
        # Group nodes by community
        communities_dict = {}
        for node, comm_id in partition.items():
            if comm_id not in communities_dict:
                communities_dict[comm_id] = []
            communities_dict[comm_id].append(node)
        
        return list(communities_dict.values())
    
    def _networkx_communities(self, graph: nx.Graph) -> List[List[str]]:
        """
        Fallback: Use NetworkX greedy modularity communities.
        
        Args:
            graph: NetworkX graph
            
        Returns:
            List of communities
        """
        logger.info("Using NetworkX greedy_modularity_communities as fallback")
        communities_generator = nx.community.greedy_modularity_communities(graph, weight='weight')
        return [list(comm) for comm in communities_generator]
    
    def assign_communities_to_graph(self, graph: nx.Graph, communities: Dict[int, Set[str]]):
        """
        Assign community IDs to graph nodes.
        
        Args:
            graph: NetworkX graph
            communities: Dictionary mapping community_id to set of entity texts
        """
        # Assign community_id to each node
        for comm_id, nodes in communities.items():
            for node in nodes:
                if node in graph:
                    graph.nodes[node]['community_id'] = comm_id
        
        # Store communities in graph attributes
        graph.graph['communities'] = communities
        logger.info(f"Assigned {len(communities)} communities to graph nodes")

