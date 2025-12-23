"""
Answer Generator that combines retrieved information and generates responses.
"""

import logging
from typing import List, Dict, Optional
from .llm_client import LLMClient
from .prompt_templates import PromptTemplates

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class AnswerGenerator:
    """
    Generates answers by combining retrieved local and global information.
    """
    
    def __init__(
        self,
        llm_client: LLMClient,
        max_context_chunks: int = 5,
        max_global_points: int = 3
    ):
        """
        Initialize answer generator.
        
        Args:
            llm_client: LLM client instance
            max_context_chunks: Maximum number of chunks to include in context
            max_global_points: Maximum number of global points to include
        """
        self.llm_client = llm_client
        self.max_context_chunks = max_context_chunks
        self.max_global_points = max_global_points
        logger.info("Initialized AnswerGenerator")
    
    def generate_answer(
        self,
        query: str,
        retrieved_local: List[Dict],
        retrieved_global: Optional[List[Dict]] = None,
        history: Optional[str] = None
    ) -> Dict:
        """
        Generate answer from retrieved information.
        
        Args:
            query: User query
            retrieved_local: Results from local search
            retrieved_global: Results from global search (optional)
            history: Conversation history (optional)
            
        Returns:
            Dictionary with answer, sources, and metadata
        """
        logger.info(f"Generating answer for query: '{query[:50]}...'")
        
        # Extract entities from local results
        entities = []
        for result in retrieved_local:
            matched_entities = result.get('matched_entities', [])
            entities.extend(matched_entities)
        entities = list(set(entities))  # Remove duplicates
        
        # Extract community summaries if available in global results
        community_summaries = None
        if retrieved_global:
            # Try to extract community info from global results
            community_summaries = []
            for point in retrieved_global[:3]:
                if 'community_id' in point:
                    community_summaries.append({
                        'community_id': point.get('community_id'),
                        'text': point.get('text', '')[:200]  # Truncate for summary
                    })
        
        # Build prompt
        prompt = PromptTemplates.build_qa_prompt(
            query=query,
            local_chunks=retrieved_local[:self.max_context_chunks],
            global_points=retrieved_global[:self.max_global_points] if retrieved_global else None,
            entities=entities[:10] if entities else None,
            community_summaries=community_summaries,
            history=history
        )
        
        # Generate answer
        try:
            answer = self.llm_client.generate(prompt)
            
            # Extract source citations from both local and global results
            sources = []
            
            # Add local chunks
            for chunk in retrieved_local[:self.max_context_chunks]:
                full_text = chunk.get('text', '')
                sources.append({
                    'chunk_id': chunk.get('chunk_id'),
                    'text_preview': full_text[:100] + '...',
                    'full_text': full_text,
                    'score': chunk.get('retrieval_score', 0.0),
                    'source_type': 'local'
                })
            
            # Add global points (chunks from global search)
            if retrieved_global:
                for point in retrieved_global[:self.max_global_points]:
                    chunk_id = point.get('chunk_id')
                    if chunk_id is not None:
                        full_text = point.get('text', '')
                        sources.append({
                            'chunk_id': chunk_id,
                            'text_preview': full_text[:100] + '...',
                            'full_text': full_text,
                            'score': point.get('score', 0.0),
                            'source_type': 'global',
                            'community_id': point.get('community_id')
                        })
            
            result = {
                'answer': answer,
                'query': query,
                'sources': sources,
                'num_sources': len(sources),
                'entities_mentioned': entities[:5],
                'retrieval_method': 'combined' if retrieved_global else 'local'
            }
            
            logger.info(f"Generated answer ({len(answer)} characters)")
            return result
            
        except Exception as e:
            logger.error(f"Failed to generate answer: {e}")
            return {
                'answer': f"I apologize, but I encountered an error while generating an answer. Please ensure Ollama is running and the model is available.",
                'query': query,
                'sources': [],
                'error': str(e)
            }
    
    def generate_with_citations(
        self,
        query: str,
        retrieved_local: List[Dict],
        retrieved_global: Optional[List[Dict]] = None
    ) -> str:
        """
        Generate answer with inline citations.
        
        Args:
            query: User query
            retrieved_local: Results from local search
            retrieved_global: Results from global search (optional)
            
        Returns:
            Answer string with citations
        """
        result = self.generate_answer(query, retrieved_local, retrieved_global)
        answer = result.get('answer', '')
        
        # Add citation markers
        sources = result.get('sources', [])
        if sources:
            citation_text = "\n\nSources:\n"
            for i, source in enumerate(sources, 1):
                citation_text += f"[{i}] Chunk {source.get('chunk_id')}: {source.get('text_preview')}\n"
            
            answer += citation_text
        
        return answer

