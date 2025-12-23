# AmbedkarGPT - SemRAG-based Q&A System

A RAG-based question-answering system following the SemRAG research paper architecture, designed to answer questions about Dr. B.R. Ambedkar's works.

## System Overview

AmbedkarGPT is a Semantic Retrieval Augmented Generation (SemRAG) system that combines local and global graph-based retrieval to answer questions about Dr. B.R. Ambedkar's works. The system implements a two-stage retrieval approach:

1. **Local Graph RAG**: Retrieves contextually relevant chunks based on entity-query similarity
2. **Global Graph RAG**: Retrieves semantically related content from knowledge graph communities

The system processes PDF documents through semantic chunking, builds a knowledge graph with entity relationships, and uses both retrieval strategies to generate accurate, context-aware answers.

## Architecture

The system follows a modular pipeline architecture:

```
PDF Document
    ↓
[Semantic Chunking] → Chunks with embeddings
    ↓
[Knowledge Graph Construction] → Graph with entities, relationships, communities
    ↓
[Query Processing]
    ├─→ [Local Graph RAG Search] → Entity-based retrieval
    ├─→ [Global Graph RAG Search] → Community-based retrieval
    └─→ [Ranking & Combination] → Final retrieved chunks
    ↓
[LLM Answer Generation] → Final answer with sources
```

## Components

### 1. **Chunking Module** (`src/chunking/`)
- **PDFLoader**: Loads and extracts text from PDF documents
- **SemanticChunker**: Implements Algorithm 1 from SemRAG paper
  - Sentence-level splitting with buffer merging
  - Embedding-based semantic similarity calculation
  - Chunk formation using cosine similarity thresholds
  - Sub-chunking for large chunks with overlap
- **BufferMerger**: Merges consecutive sentences to preserve local context

### 2. **Knowledge Graph Module** (`src/graph/`)
- **EntityExtractor**: Extracts named entities using spaCy NER
- **GraphBuilder**: Constructs NetworkX graph with entities as nodes and relationships as edges
- **CommunityDetector**: Detects semantic communities using Leiden/Louvain algorithms
- **CommunitySummarizer**: Generates LLM-based summaries for each community
- **KnowledgeGraphBuilder**: Orchestrates the complete graph construction pipeline

### 3. **Retrieval Module** (`src/retrieval/`)
- **LocalGraphRAGSearch**: Implements Equation 4 from SemRAG paper
  - Filters entities by query similarity (τ_e threshold)
  - Retrieves chunks connected to relevant entities (τ_d threshold)
- **GlobalGraphRAGSearch**: Implements Equation 5 from SemRAG paper
  - Identifies top-k communities relevant to query
  - Retrieves representative chunks from each community
- **Ranker**: Combines and re-ranks results from both retrieval strategies

### 4. **LLM Module** (`src/llm/`)
- **LLMClient**: Interfaces with Ollama API for LLM inference
- **AnswerGenerator**: Generates answers using retrieved context
- **PromptTemplates**: Manages prompt templates for answer generation

### 5. **Pipeline Module** (`src/pipeline/`)
- **SemRAGPipeline**: Main orchestrator that connects all components
  - Document processing (chunking + graph construction)
  - Query processing (retrieval + answer generation)
  - Caching and state management

## Workflow

### Document Processing Phase

1. **PDF Loading**: Extracts text from PDF documents
2. **Semantic Chunking**:
   - Splits text into sentences
   - Applies buffer merging to preserve context
   - Generates embeddings for each segment
   - Forms chunks based on similarity thresholds
   - Splits large chunks into sub-chunks with overlap
3. **Knowledge Graph Construction**:
   - Extracts entities and relationships from chunks
   - Builds graph structure (nodes=entities, edges=relationships)
   - Detects communities using graph algorithms
   - Generates community summaries (optional)
4. **Caching**: Saves chunks and graph for future use

### Query Processing Phase

1. **Local Search**: 
   - Finds entities similar to query (above τ_e threshold)
   - Retrieves chunks connected to those entities (above τ_d threshold)
   - Returns top-k local results
2. **Global Search** (optional):
   - Identifies top-k communities relevant to query
   - Retrieves representative chunks from each community
3. **Ranking**: Combines and re-ranks results from both strategies
4. **Answer Generation**: Uses LLM to generate answer from retrieved context
5. **Response**: Returns answer with source citations and metadata

## Project Structure

```
ambedkargpt/
├── data/
│   ├── Ambedkar_works.pdf
│   └── processed/
│       ├── chunks.json
│       └── knowledge_graph.pkl
├── src/
│   ├── chunking/          # Semantic chunking (Task 1)
│   ├── graph/             # Knowledge graph construction (Task 2)
│   ├── retrieval/         # Local and Global RAG search (Task 3)
│   ├── llm/               # LLM integration (Task 4)
│   └── pipeline/          # Main pipeline (Task 5)
├── tests/
│   ├── test_chunking.py
│   ├── test_retrieval.py
│   └── test_integration.py
├── config.yaml
├── requirements.txt
└── README.md
```

## Setup

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Download spaCy model:**
   ```bash
   python -m spacy download en_core_web_sm
   ```

3. **Install Ollama (for LLM):**
   - Download from https://ollama.ai
   - Pull a model: `ollama pull llama3:8b` or `ollama pull mistral:7b`

## Usage

### Quick Start

1. **Process Documents** (one-time setup):
   ```python
   from src.pipeline.semrag_pipeline import SemRAGPipeline
   
   pipeline = SemRAGPipeline()
   pipeline.process_documents()  # Processes PDF and builds knowledge graph
   ```

2. **Query the System**:
   ```python
   result = pipeline.query("What is the caste system according to Ambedkar?")
   print(result['answer'])
   print(f"Sources: {len(result['sources'])} chunks")
   ```

### Web Interface

Launch the Streamlit web app:
```bash
cd ambedkargpt
streamlit run web_app.py
```

Features:
- Interactive Q&A interface
- Upload custom PDF documents
- View source citations
- Demo questions included

### Command-Line Demo

Run the demo script:
```bash
python demo.py
```

This will:
- Process documents (loads from cache if available)
- Run a series of demo queries
- Display answers with sources
- Enter interactive mode for custom queries

### Testing Individual Components

**Test Semantic Chunking:**
```bash
python tests/test_chunking.py
```

**Test Retrieval:**
```bash
python tests/test_retrieval.py
```

**Test Integration:**
```bash
python tests/test_integration.py
```

## Key Features

- **Semantic Chunking**: Preserves semantic coherence using embedding-based similarity
- **Dual Retrieval Strategy**: Combines local (entity-based) and global (community-based) retrieval
- **Knowledge Graph**: Structured representation of entities and relationships
- **Community Detection**: Identifies semantic clusters for global retrieval
- **Source Attribution**: Provides citations and source chunks for transparency
- **Caching**: Efficient caching of processed chunks and knowledge graph
- **Web Interface**: User-friendly Streamlit-based UI
- **Configurable**: Extensive configuration options via YAML

## Configuration

Edit `config.yaml` to customize system behavior:

### Chunking Parameters
- `similarity_threshold`: Cosine similarity threshold for chunk formation (default: 0.7)
- `max_chunk_tokens`: Maximum tokens per chunk (default: 1024)
- `buffer_size`: Number of consecutive sentences to merge (default: 2)
- `sub_chunk_tokens`: Size of sub-chunks for large chunks (default: 128)
- `sub_chunk_overlap`: Overlap between sub-chunks (default: 32)

### Retrieval Parameters
- `tau_e`: Entity similarity threshold for local search (default: 0.6)
- `tau_d`: Document similarity threshold for local search (default: 0.5)
- `top_k`: Number of results from local search (default: 5)
- `top_k_communities`: Number of communities for global search (default: 3)
- `top_k_points`: Number of chunks per community (default: 5)

### Knowledge Graph Parameters
- `community_algorithm`: Algorithm for community detection - "leiden" or "louvain" (default: "leiden")
- `min_entity_frequency`: Minimum entity frequency to include (default: 2)
- `relationship_threshold`: Threshold for relationship extraction (default: 0.3)

### LLM Parameters
- `model`: Ollama model name (default: "llama3:8b")
- `temperature`: Generation temperature (default: 0.7)
- `max_tokens`: Maximum tokens in response (default: 512)
- `base_url`: Ollama API URL (default: "http://localhost:11434")

### Performance Parameters
- `use_gpu`: Enable GPU acceleration if available (default: true)
- `num_workers`: Parallel workers for processing (default: 4)
- `skip_summaries`: Skip community summaries for faster processing (default: false)

## Implementation Status

- [x] Task 1: Data Preparation & Semantic Chunking
- [x] Task 2: Knowledge Graph Construction
- [x] Task 3: Retrieval Implementation
- [x] Task 4: LLM Integration
- [x] Task 5: Main Pipeline

## API Reference

### SemRAGPipeline

Main pipeline class for document processing and querying.

**Methods:**

- `process_documents(pdf_path=None, force_reprocess=False)`: Process PDF documents and build knowledge graph
- `query(question, use_global=True)`: Answer a question using the SemRAG pipeline
- `is_ready()`: Check if pipeline is ready to answer questions
- `save_chunks(filepath)`: Save chunks to JSON file
- `load_chunks(filepath)`: Load chunks from JSON file
- `save_knowledge_graph(filepath)`: Save knowledge graph to pickle file
- `load_knowledge_graph(filepath)`: Load knowledge graph from pickle file

**Example:**
```python
from src.pipeline.semrag_pipeline import SemRAGPipeline

# Initialize pipeline
pipeline = SemRAGPipeline()

# Process documents (one-time)
pipeline.process_documents()

# Query the system
result = pipeline.query("What are Ambedkar's views on democracy?")

# Access results
answer = result['answer']
sources = result['sources']
entities = result['entities_mentioned']
local_results = result['num_local_results']
global_results = result['num_global_results']
```

## Requirements

- **Python**: 3.9 or higher
- **Dependencies**: See `requirements.txt` for full list
- **spaCy Model**: `en_core_web_sm` (download via `python -m spacy download en_core_web_sm`)
- **Ollama**: Required for LLM inference (download from https://ollama.ai)
  - Recommended models: `llama3:8b` or `mistral:7b`
  - Pull model: `ollama pull llama3:8b`

## Dependencies

Key dependencies include:
- `sentence-transformers`: For embedding generation
- `networkx`: For knowledge graph construction
- `spacy`: For named entity recognition
- `pypdf`: For PDF text extraction
- `streamlit`: For web interface
- `ollama`: For LLM inference (via API)
- `numpy`, `scipy`: For numerical operations
- `yaml`: For configuration management

## Notes

- The system caches processed chunks and knowledge graph for faster subsequent runs
- First-time document processing may take several minutes depending on document size
- GPU acceleration is automatically used if available (CUDA-compatible GPU)
- Community summaries can be skipped for faster processing (set `performance.skip_summaries: true`)

