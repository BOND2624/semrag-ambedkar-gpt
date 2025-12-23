"""
Main SemRAG Pipeline - Connects all components.
"""

import logging
import json
import pickle
from pathlib import Path
from typing import Dict, List, Optional
import yaml

from chunking import PDFLoader, SemanticChunker, BufferMerger
from graph import KnowledgeGraphBuilder
from retrieval import LocalGraphRAGSearch, GlobalGraphRAGSearch, Ranker
from llm import LLMClient, AnswerGenerator

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SemRAGPipeline:
    """
    Main pipeline that orchestrates all SemRAG components.
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize the SemRAG pipeline.
        
        Args:
            config_path: Path to config.yaml file. If None, uses default.
        """
        # Load configuration
        if config_path is None:
            config_path = Path(__file__).parent.parent.parent / "config.yaml"
        
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.chunks: Optional[List[Dict]] = None
        self.knowledge_graph: Optional[KnowledgeGraphBuilder] = None
        
        # Initialize components
        self._initialize_components()
        
        logger.info("SemRAG Pipeline initialized")
    
    def _initialize_components(self):
        """Initialize all pipeline components."""
        chunking_config = self.config['chunking']
        graph_config = self.config['graph']
        retrieval_config = self.config['retrieval']
        llm_config = self.config['llm']
        
        # Performance config
        perf_config = self.config.get('performance', {})
        
        # Chunking components (will be initialized when needed)
        self.semantic_chunker = SemanticChunker(
            embedding_model=chunking_config['embedding_model'],
            similarity_threshold=chunking_config['similarity_threshold'],
            max_chunk_tokens=chunking_config['max_chunk_tokens'],
            sub_chunk_tokens=chunking_config['sub_chunk_tokens'],
            sub_chunk_overlap=chunking_config['sub_chunk_overlap'],
            min_chunk_size=chunking_config['min_chunk_size'],
            batch_size=chunking_config.get('batch_size', 64),
            use_gpu=perf_config.get('use_gpu', True)
        )
        self.buffer_merger = BufferMerger(
            buffer_size=chunking_config['buffer_size']
        )
        
        # Retrieval components
        self.local_search = LocalGraphRAGSearch(
            embedding_model=chunking_config['embedding_model'],
            tau_e=retrieval_config['local_search']['tau_e'],
            tau_d=retrieval_config['local_search']['tau_d'],
            top_k=retrieval_config['local_search']['top_k']
        )
        
        self.global_search = GlobalGraphRAGSearch(
            embedding_model=chunking_config['embedding_model'],
            top_k_communities=retrieval_config['global_search']['top_k_communities'],
            top_k_points=retrieval_config['global_search']['top_k_points']
        )
        
        self.ranker = Ranker(
            local_weight=0.6,
            global_weight=0.4
        )
        
        # LLM components
        self.llm_client = LLMClient(
            model=llm_config['model'],
            base_url=llm_config['base_url'],
            temperature=llm_config['temperature'],
            max_tokens=llm_config['max_tokens']
        )
        
        self.answer_generator = AnswerGenerator(self.llm_client)
    
    def process_documents(self, pdf_path: Optional[str] = None, force_reprocess: bool = False):
        """
        Process PDF documents: chunking and knowledge graph construction.
        
        Args:
            pdf_path: Path to PDF file. If None, uses config path.
            force_reprocess: If True, reprocess even if cached files exist.
        """
        paths = self.config['paths']
        
        if pdf_path is None:
            pdf_path = paths['pdf_path']
        
        chunks_path = paths['chunks_path']
        graph_path = paths['graph_path']
        
        # Check if cached files exist
        chunks_file = Path(chunks_path)
        graph_file = Path(graph_path)
        
        if not force_reprocess and chunks_file.exists() and graph_file.exists():
            logger.info("Loading cached chunks and knowledge graph...")
            self.load_chunks(chunks_path)
            self.load_knowledge_graph(graph_path)
            return
        
        logger.info("Processing documents from scratch...")
        
        # Step 1: Load PDF
        logger.info(f"Loading PDF: {pdf_path}")
        pdf_loader = PDFLoader(pdf_path)
        text = pdf_loader.load()
        
        # Step 2: Semantic Chunking (Algorithm 1)
        # Buffer merging is now integrated into semantic chunking
        logger.info("Performing semantic chunking (Algorithm 1)...")
        logger.info("This may take a few minutes for large documents...")
        buffer_size = self.config['chunking'].get('buffer_size', 2)
        chunks = self.semantic_chunker.chunk_document(text, buffer_size=buffer_size)
        logger.info(f"✓ Chunking complete: {len(chunks)} chunks created")
        
        # Note: Buffer merging is now part of Algorithm 1 (happens at sentence level)
        # The old separate buffer merging step is no longer needed
        merged_chunks = chunks
        
        # Step 4: Save chunks
        self.chunks = merged_chunks
        self.save_chunks(chunks_path)
        logger.info(f"Saved {len(merged_chunks)} chunks")
        
        # Step 5: Build Knowledge Graph
        logger.info("Building knowledge graph...")
        self.knowledge_graph = KnowledgeGraphBuilder(self.config)
        # OPTIMIZATION: Make summaries optional for faster processing
        perf_config = self.config.get('performance', {})
        generate_summaries = not perf_config.get('skip_summaries', False)
        if not generate_summaries:
            logger.info("Skipping community summaries for faster processing (set performance.skip_summaries=false to enable)")
        graph = self.knowledge_graph.build(merged_chunks, generate_summaries=generate_summaries)
        logger.info(f"Knowledge graph built with {graph.number_of_nodes()} nodes")
        
        # Step 6: Save knowledge graph
        self.save_knowledge_graph(graph_path)
        logger.info("Document processing complete!")
    
    def save_chunks(self, filepath: str):
        """Save chunks to JSON file."""
        chunks_file = Path(filepath)
        chunks_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(chunks_file, 'w', encoding='utf-8') as f:
            json.dump(self.chunks, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Saved chunks to {filepath}")
    
    def load_chunks(self, filepath: str):
        """Load chunks from JSON file."""
        with open(filepath, 'r', encoding='utf-8') as f:
            self.chunks = json.load(f)
        
        logger.info(f"Loaded {len(self.chunks)} chunks from {filepath}")
    
    def save_knowledge_graph(self, filepath: str):
        """Save knowledge graph to pickle file."""
        graph_file = Path(filepath)
        graph_file.parent.mkdir(parents=True, exist_ok=True)
        
        self.knowledge_graph.save(filepath)
    
    def load_knowledge_graph(self, filepath: str):
        """Load knowledge graph from pickle file."""
        self.knowledge_graph = KnowledgeGraphBuilder(self.config)
        self.knowledge_graph.load(filepath)
    
    def query(self, question: str, use_global: bool = True) -> Dict:
        """
        Answer a question using the SemRAG pipeline.
        
        Args:
            question: User question
            use_global: Whether to use global search in addition to local search
            
        Returns:
            Dictionary with answer, sources, and metadata
        """
        if self.chunks is None or self.knowledge_graph is None:
            raise ValueError("Pipeline not initialized. Call process_documents() first.")
        
        logger.info(f"Processing query: '{question[:50]}...'")
        
        # Step 1: Local Graph RAG Search
        logger.info("Performing local search...")
        local_results = self.local_search.search(
            question,
            self.knowledge_graph.graph,
            self.chunks
        )
        
        # If local search returns no results, log a warning
        if len(local_results) == 0:
            logger.warning("Local search returned 0 results. Relying on global search.")
        
        # Step 2: Global Graph RAG Search (optional)
        global_results = None
        if use_global:
            logger.info("Performing global search...")
            global_results = self.global_search.search(
                question,
                self.knowledge_graph.graph,
                self.chunks
            )
            
            # If both local and global are empty, try to use global anyway
            if len(local_results) == 0 and len(global_results) == 0:
                logger.warning("Both local and global search returned 0 results. Answer may be limited.")
        
        # Step 3: Rank and combine results
        logger.info("Ranking and combining results...")
        final_results = self.ranker.combine_results(
            local_results,
            global_results if use_global else None
        )
        
        # Step 4: Generate answer
        logger.info("Generating answer...")
        answer = self.answer_generator.generate_answer(
            query=question,
            retrieved_local=local_results,
            retrieved_global=global_results if use_global else None
        )
        
        # Add final ranked results to answer metadata
        answer['ranked_results'] = final_results[:5]
        answer['num_local_results'] = len(local_results)
        answer['num_global_results'] = len(global_results) if global_results else 0
        
        logger.info("Query processing complete!")
        return answer
    
    def is_ready(self) -> bool:
        """
        Check if pipeline is ready to answer questions.
        
        Returns:
            True if chunks and graph are loaded
        """
        return self.chunks is not None and self.knowledge_graph is not None

