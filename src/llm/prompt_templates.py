"""
Prompt templates for integrating retrieved graph info into queries.
"""

from typing import List, Dict, Optional


class PromptTemplates:
    """
    Prompt templates for answer generation.
    """
    
    @staticmethod
    def format_context_chunks(chunks: List[Dict], max_chunks: int = 5) -> str:
        """
        Format retrieved chunks into context string.
        
        Args:
            chunks: List of retrieved chunk dictionaries
            max_chunks: Maximum number of chunks to include
            
        Returns:
            Formatted context string
        """
        context_parts = []
        
        for i, chunk in enumerate(chunks[:max_chunks], 1):
            chunk_text = chunk.get('text', '')
            chunk_id = chunk.get('chunk_id', i - 1)
            
            context_parts.append(f"[Context {i} (Chunk {chunk_id})]:\n{chunk_text}")
        
        return "\n\n".join(context_parts)
    
    @staticmethod
    def format_entities(entities: List[str], max_entities: int = 10) -> str:
        """
        Format entities into string.
        
        Args:
            entities: List of entity names
            max_entities: Maximum number of entities to include
            
        Returns:
            Formatted entities string
        """
        if not entities:
            return "None"
        
        return ", ".join(entities[:max_entities])
    
    @staticmethod
    def format_community_summaries(
        communities: List[Dict],
        max_communities: int = 3
    ) -> str:
        """
        Format community summaries into string.
        
        Args:
            communities: List of community dictionaries with summaries
            max_communities: Maximum number of communities to include
            
        Returns:
            Formatted community summaries string
        """
        if not communities:
            return "None"
        
        summary_parts = []
        for i, comm in enumerate(communities[:max_communities], 1):
            comm_id = comm.get('community_id', i - 1)
            summary = comm.get('summary', comm.get('text', ''))
            summary_parts.append(f"Community {comm_id}: {summary}")
        
        return "\n".join(summary_parts)
    
    @staticmethod
    def build_qa_prompt(
        query: str,
        local_chunks: List[Dict],
        global_points: Optional[List[Dict]] = None,
        entities: Optional[List[str]] = None,
        community_summaries: Optional[List[Dict]] = None,
        history: Optional[str] = None
    ) -> str:
        """
        Build prompt for question-answering.
        
        Args:
            query: User query
            local_chunks: Retrieved chunks from local search
            global_points: Retrieved points from global search (optional)
            entities: Relevant entities (optional)
            community_summaries: Community summaries (optional)
            history: Conversation history (optional)
            
        Returns:
            Formatted prompt
        """
        # Format context from local chunks
        context = PromptTemplates.format_context_chunks(local_chunks)
        
        # Format global points if available
        global_context = ""
        if global_points:
            global_parts = []
            for i, point in enumerate(global_points[:3], 1):
                point_text = point.get('text', '')
                chunk_id = point.get('chunk_id', 'N/A')
                global_parts.append(f"[Global Context {i} (Chunk {chunk_id})]:\n{point_text}")
            global_context = "\n\n".join(global_parts)
        
        # Format entities
        entities_str = ""
        if entities:
            entities_str = f"\nRelevant Entities: {PromptTemplates.format_entities(entities)}"
        
        # Format community summaries
        comm_summaries_str = ""
        if community_summaries:
            comm_summaries_str = f"\n\nCommunity Summaries:\n{PromptTemplates.format_community_summaries(community_summaries)}"
        
        # Format history
        history_str = ""
        if history:
            history_str = f"\n\nPrevious conversation:\n{history}"
        
        # Build prompt
        prompt = f"""You are an expert assistant helping answer questions about Dr. B.R. Ambedkar's works and ideas.

Use the following context from the document to answer the question accurately and comprehensively.

{context}

{global_context if global_context else ''}{entities_str}{comm_summaries_str}{history_str}

Question: {query}

Instructions:
1. Answer the question based ONLY on the provided context.
2. If the context doesn't contain enough information, say so clearly.
3. Be accurate and use specific details from the context.
4. Do NOT include chunk IDs or bracketed citations in the answer text. Keep the answer clean and concise.
5. If relevant, mention which concepts or entities are discussed.

Answer:"""
        
        return prompt
    
    @staticmethod
    def build_summarization_prompt(text: str, summary_type: str = "concise") -> str:
        """
        Build prompt for summarization.
        
        Args:
            text: Text to summarize
            summary_type: Type of summary (concise, detailed, etc.)
            
        Returns:
            Formatted prompt
        """
        length_instruction = {
            "concise": "2-3 sentences",
            "detailed": "a paragraph",
            "brief": "1-2 sentences"
        }.get(summary_type, "2-3 sentences")
        
        prompt = f"""Summarize the following text in {length_instruction}:

{text}

Summary:"""
        
        return prompt

