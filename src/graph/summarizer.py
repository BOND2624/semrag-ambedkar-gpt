"""
Community Summarizer.

Generates summaries for each community using LLM.
"""

import logging
from typing import Dict, List, Set
import requests
import json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CommunitySummarizer:
    """
    Generates summaries for communities using LLM.
    """
    
    def __init__(self, model: str = "llama3:8b", base_url: str = "http://localhost:11434"):
        """
        Initialize community summarizer.
        
        Args:
            model: Ollama model name
            base_url: Ollama API base URL
        """
        self.model = model
        self.base_url = base_url
        logger.info(f"Initialized community summarizer with model: {model}")
    
    def summarize_community(
        self,
        community_id: int,
        entities: Set[str],
        chunks: List[Dict],
        graph: any  # NetworkX graph
    ) -> str:
        """
        Generate summary for a community.
        
        Args:
            community_id: Community ID
            entities: Set of entity texts in the community
            chunks: List of all chunks (to find relevant chunks)
            graph: NetworkX graph
            
        Returns:
            Community summary text
        """
        # Find chunks that contain entities from this community
        relevant_chunks = []
        entity_list = list(entities)
        
        for chunk in chunks:
            chunk_text = chunk.get('text', '').lower()
            # Check if any entity from this community appears in the chunk
            if any(entity.lower() in chunk_text for entity in entity_list):
                relevant_chunks.append(chunk)
        
        # Get sample text from relevant chunks
        sample_text = ' '.join([chunk.get('text', '')[:200] for chunk in relevant_chunks[:3]])
        
        # Create prompt
        prompt = f"""Summarize the following group of related entities and their context:

Entities: {', '.join(entity_list[:10])}

Relevant context:
{sample_text[:500]}

Provide a concise summary (2-3 sentences) describing what this group of entities represents and their main themes:"""
        
        try:
            summary = self._call_llm(prompt)
            return summary
        except Exception as e:
            logger.warning(f"Failed to generate summary for community {community_id}: {e}")
            # Fallback: create simple summary from entity names
            return f"This community contains {len(entities)} related entities including: {', '.join(entity_list[:5])}."
    
    def _call_llm(self, prompt: str) -> str:
        """
        Call Ollama LLM API.
        
        Args:
            prompt: Input prompt
            
        Returns:
            Generated text
        """
        url = f"{self.base_url}/api/generate"
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False
        }
        
        try:
            response = requests.post(url, json=payload, timeout=30)
            response.raise_for_status()
            result = response.json()
            return result.get('response', '').strip()
        except requests.exceptions.RequestException as e:
            logger.error(f"LLM API call failed: {e}")
            raise
    
    def summarize_all_communities(
        self,
        communities: Dict[int, Set[str]],
        chunks: List[Dict],
        graph: any
    ) -> Dict[int, str]:
        """
        Generate summaries for all communities.
        
        Args:
            communities: Dictionary mapping community_id to set of entities
            chunks: List of all chunks
            graph: NetworkX graph
            
        Returns:
            Dictionary mapping community_id to summary text
        """
        logger.info(f"Generating summaries for {len(communities)} communities...")
        
        summaries = {}
        for comm_id, entities in communities.items():
            logger.info(f"Summarizing community {comm_id} ({len(entities)} entities)...")
            summary = self.summarize_community(comm_id, entities, chunks, graph)
            summaries[comm_id] = summary
        
        logger.info(f"Generated {len(summaries)} community summaries")
        return summaries

