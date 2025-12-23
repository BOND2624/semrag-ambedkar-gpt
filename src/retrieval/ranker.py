"""
Ranker for re-ranking and combining retrieval results.
"""

import logging
from typing import List, Dict
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Ranker:
    """
    Ranks and combines retrieval results from local and global search.
    """
    
    def __init__(self, local_weight: float = 0.6, global_weight: float = 0.4):
        """
        Initialize ranker.
        
        Args:
            local_weight: Weight for local search results
            global_weight: Weight for global search results
        """
        self.local_weight = local_weight
        self.global_weight = global_weight
        logger.info(f"Initialized Ranker (local_weight={local_weight}, global_weight={global_weight})")
    
    def rerank(self, results: List[Dict], top_k: int = 10) -> List[Dict]:
        """
        Re-rank results by score.
        
        Args:
            results: List of result dictionaries with 'retrieval_score' or 'score'
            top_k: Number of top results to return
            
        Returns:
            Re-ranked results
        """
        # Normalize scores if needed
        if results:
            scores = [r.get('retrieval_score', r.get('score', 0.0)) for r in results]
            max_score = max(scores) if scores else 1.0
            
            for result in results:
                score = result.get('retrieval_score', result.get('score', 0.0))
                result['normalized_score'] = score / max_score if max_score > 0 else 0.0
        
        # Sort by score
        sorted_results = sorted(
            results,
            key=lambda x: x.get('retrieval_score', x.get('score', 0.0)),
            reverse=True
        )
        
        return sorted_results[:top_k]
    
    def combine_results(
        self,
        local_results: List[Dict],
        global_results: List[Dict],
        top_k: int = 10
    ) -> List[Dict]:
        """
        Combine local and global search results.
        
        Args:
            local_results: Results from local search
            global_results: Results from global search
            top_k: Number of top results to return
            
        Returns:
            Combined and ranked results
        """
        # Normalize scores from both methods to [0, 1] range before combining
        all_results = []
        
        # Normalize local scores to [0, 1]
        local_scores = [r.get('retrieval_score', 0.0) for r in local_results]
        local_min = min(local_scores) if local_scores else 0.0
        local_max = max(local_scores) if local_scores else 1.0
        local_range = local_max - local_min if local_max > local_min else 1.0
        
        # Normalize global scores to [0, 1]
        global_scores = [r.get('score', 0.0) for r in global_results]
        global_min = min(global_scores) if global_scores else 0.0
        global_max = max(global_scores) if global_scores else 1.0
        global_range = global_max - global_min if global_max > global_min else 1.0
        
        # Add local results with normalized score and weight
        for result in local_results:
            score = result.get('retrieval_score', 0.0)
            # Min-max normalization to [0, 1]
            normalized_score = (score - local_min) / local_range if local_range > 0 else 0.0
            result['combined_score'] = normalized_score * self.local_weight
            result['source'] = 'local'
            result['normalized_local_score'] = normalized_score
            all_results.append(result)
        
        # Add global results with normalized score and weight
        for result in global_results:
            score = result.get('score', 0.0)
            # Min-max normalization to [0, 1]
            normalized_score = (score - global_min) / global_range if global_range > 0 else 0.0
            result['combined_score'] = normalized_score * self.global_weight
            result['source'] = 'global'
            result['normalized_global_score'] = normalized_score
            all_results.append(result)
        
        # Remove duplicates (same chunk_id)
        seen_chunks = set()
        unique_results = []
        
        for result in all_results:
            chunk_id = result.get('chunk_id')
            if chunk_id not in seen_chunks:
                seen_chunks.add(chunk_id)
                unique_results.append(result)
            else:
                # If duplicate, keep the one with higher score
                for i, existing in enumerate(unique_results):
                    if existing.get('chunk_id') == chunk_id:
                        if result['combined_score'] > existing.get('combined_score', 0.0):
                            unique_results[i] = result
                        break
        
        # Sort by combined score
        unique_results.sort(key=lambda x: x.get('combined_score', 0.0), reverse=True)
        
        return unique_results[:top_k]

