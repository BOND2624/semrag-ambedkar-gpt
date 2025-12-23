"""
Entity Extraction using spaCy NER.

Extracts named entities (PERSON, ORG, GPE, etc.) from chunks
and identifies relationships between entities.
"""

import logging
from typing import List, Dict, Set, Tuple, Optional
import spacy
from collections import defaultdict, Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import partial

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class EntityExtractor:
    """
    Extracts entities and relationships from text chunks using spaCy.
    """
    
    def __init__(self, model_name: str = "en_core_web_sm", min_entity_frequency: int = 2, num_workers: int = 4):
        """
        Initialize entity extractor.
        
        Args:
            model_name: spaCy model name
            min_entity_frequency: Minimum frequency for entity to be included
            num_workers: Number of parallel workers for entity extraction
        """
        try:
            self.nlp = spacy.load(model_name)
        except OSError:
            logger.error(f"spaCy model '{model_name}' not found. Please install it with: python -m spacy download {model_name}")
            raise
        
        self.min_entity_frequency = min_entity_frequency
        self.num_workers = num_workers
        logger.info(f"Loaded spaCy model: {model_name} (workers={num_workers})")
    
    def extract_entities_from_chunk(self, chunk: Dict) -> List[Dict]:
        """
        Extract entities from a single chunk.
        
        Args:
            chunk: Chunk dictionary with 'text' field
            
        Returns:
            List of entity dictionaries with text, label, start, end, chunk_id
        """
        text = chunk.get('text', '')
        chunk_id = chunk.get('chunk_id', -1)
        
        doc = self.nlp(text)
        entities = []
        
        for ent in doc.ents:
            # Filter out common non-meaningful entities
            if ent.label_ in ['PERSON', 'ORG', 'GPE', 'LOC', 'EVENT', 'WORK_OF_ART', 'LAW']:
                entities.append({
                    'text': ent.text.strip(),
                    'label': ent.label_,
                    'start': ent.start_char,
                    'end': ent.end_char,
                    'chunk_id': chunk_id
                })
        
        return entities
    
    def extract_entities_from_chunks(self, chunks: List[Dict]) -> Dict[str, Dict]:
        """
        Extract all entities from chunks and aggregate by entity text.
        Uses parallel processing for faster extraction.
        
        Args:
            chunks: List of chunk dictionaries
            
        Returns:
            Dictionary mapping entity text to entity info (frequency, labels, chunk_ids)
        """
        logger.info(f"Extracting entities from {len(chunks)} chunks (workers={self.num_workers})...")
        
        entity_counter = Counter()
        entity_info = defaultdict(lambda: {
            'labels': set(),
            'chunk_ids': set(),
            'frequency': 0
        })
        
        # OPTIMIZATION: Parallel entity extraction
        if self.num_workers > 1 and len(chunks) > 10:
            # Process chunks in parallel
            with ThreadPoolExecutor(max_workers=self.num_workers) as executor:
                # Submit all tasks
                future_to_chunk = {
                    executor.submit(self.extract_entities_from_chunk, chunk): chunk 
                    for chunk in chunks
                }
                
                # Collect results as they complete
                for future in as_completed(future_to_chunk):
                    try:
                        entities = future.result()
                        chunk = future_to_chunk[future]
                        
                        for entity in entities:
                            entity_text = entity['text'].lower().strip()
                            entity_counter[entity_text] += 1
                            entity_info[entity_text]['labels'].add(entity['label'])
                            entity_info[entity_text]['chunk_ids'].add(entity['chunk_id'])
                            entity_info[entity_text]['frequency'] = entity_counter[entity_text]
                    except Exception as e:
                        logger.warning(f"Error extracting entities from chunk: {e}")
        else:
            # Sequential processing for small batches
            for chunk in chunks:
                entities = self.extract_entities_from_chunk(chunk)
                
                for entity in entities:
                    entity_text = entity['text'].lower().strip()
                    entity_counter[entity_text] += 1
                    entity_info[entity_text]['labels'].add(entity['label'])
                    entity_info[entity_text]['chunk_ids'].add(entity['chunk_id'])
                    entity_info[entity_text]['frequency'] = entity_counter[entity_text]
        
        # Filter by minimum frequency and normalize
        filtered_entities = {}
        for entity_text, info in entity_info.items():
            if info['frequency'] >= self.min_entity_frequency:
                # Use most common label
                most_common_label = max(
                    (label for label in info['labels']),
                    key=lambda l: sum(1 for e in entity_info.values() if l in e['labels'])
                )
                
                filtered_entities[entity_text] = {
                    'text': entity_text,
                    'label': most_common_label,
                    'frequency': info['frequency'],
                    'chunk_ids': list(info['chunk_ids'])
                }
        
        logger.info(f"Extracted {len(filtered_entities)} unique entities (min_freq={self.min_entity_frequency})")
        return filtered_entities
    
    def extract_relationships(self, chunk: Dict, entities: Dict[str, Dict]) -> List[Tuple[str, str, str]]:
        """
        Extract relationships between entities in a chunk using dependency parsing.
        
        Args:
            chunk: Chunk dictionary
            entities: Dictionary of extracted entities
            
        Returns:
            List of (entity1, relationship, entity2) tuples
        """
        text = chunk.get('text', '')
        doc = self.nlp(text)
        
        # Get entity spans in this chunk
        chunk_entities = [e for e in entities.values() if chunk.get('chunk_id') in e['chunk_ids']]
        if len(chunk_entities) < 2:
            return []
        
        relationships = []
        entity_texts = [e['text'] for e in chunk_entities]
        
        # Find co-occurring entities and extract relationships
        for i, ent1 in enumerate(chunk_entities):
            for ent2 in chunk_entities[i+1:]:
                # Check if entities appear in the same sentence
                ent1_span = None
                ent2_span = None
                
                for sent in doc.sents:
                    sent_text = sent.text.lower()
                    if ent1['text'] in sent_text and ent2['text'] in sent_text:
                        # Find dependency path between entities
                        # Simple heuristic: if they're in the same sentence, there's a relationship
                        relationships.append((
                            ent1['text'],
                            'related_to',  # Generic relationship type
                            ent2['text']
                        ))
                        break
        
        return relationships
    
    def extract_all_relationships(self, chunks: List[Dict], entities: Dict[str, Dict]) -> List[Dict]:
        """
        Extract all relationships from chunks.
        
        Args:
            chunks: List of chunk dictionaries
            entities: Dictionary of extracted entities
            
        Returns:
            List of relationship dictionaries
        """
        logger.info("Extracting relationships between entities...")
        
        all_relationships = []
        relationship_counter = Counter()
        
        for chunk in chunks:
            relationships = self.extract_relationships(chunk, entities)
            for rel in relationships:
                # Normalize relationship direction
                entity1, rel_type, entity2 = rel
                if entity1 > entity2:
                    entity1, entity2 = entity2, entity1
                
                relationship_key = (entity1, rel_type, entity2)
                relationship_counter[relationship_key] += 1
        
        # Create relationship dictionaries
        for (entity1, rel_type, entity2), count in relationship_counter.items():
            all_relationships.append({
                'source': entity1,
                'target': entity2,
                'relationship': rel_type,
                'weight': count,
                'frequency': count
            })
        
        logger.info(f"Extracted {len(all_relationships)} unique relationships")
        return all_relationships

