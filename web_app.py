"""
Streamlit web UI for the SemRAG Ambedkar Q&A system.

Launch with:
    cd ambedkargpt
    streamlit run web_app.py
"""

import sys
import tempfile
import shutil
from pathlib import Path
from typing import List, Dict, Optional

import streamlit as st

# Ensure src is on path
ROOT = Path(__file__).parent
SRC_PATH = ROOT / "src"
sys.path.insert(0, str(SRC_PATH))

from pipeline.semrag_pipeline import SemRAGPipeline  # noqa: E402


@st.cache_resource(show_spinner=False)
def load_pipeline() -> SemRAGPipeline:
    """Initialize pipeline once."""
    return SemRAGPipeline()


def ensure_ready(pipeline: SemRAGPipeline) -> bool:
    """Process documents if needed and check readiness."""
    if not pipeline.is_ready():
        try:
            pipeline.process_documents(force_reprocess=False)
        except FileNotFoundError as e:
            st.error(f"PDF not found: {e}")
            return False
        except Exception as e:
            st.error(f"Failed to process documents: {e}")
            return False
    return pipeline.is_ready()


def render_sources(sources: List[Dict], max_items: int = 5):
    """Display sources split by local/global so global items are visible."""
    if not sources:
        st.write("No sources returned.")
        return

    local = [s for s in sources if s.get("source_type") == "local"]
    global_ = [s for s in sources if s.get("source_type") == "global"]

    def _render(title: str, items: List[Dict]):
        st.markdown(f"**{title} ({len(items)})**")
        if not items:
            st.write("None")
            return
        for i, src in enumerate(items[:max_items], 1):
            chunk_id = src.get("chunk_id", "N/A")
            score = src.get("score", 0.0)
            preview = src.get("text_preview", "")[:160]
            full_text = src.get("full_text", "")
            st.markdown(f"- [{i}] Chunk {chunk_id} (score: {score:.3f})")
            st.caption(preview + "…")
            if full_text:
                st.write(full_text)

    _render("Local sources", local)
    _render("Global sources", global_)


def run_query(pipeline: SemRAGPipeline, query: str):
    with st.spinner("Retrieving and generating answer..."):
        result = pipeline.query(query, use_global=True)
    answer = result.get("answer", "No answer generated.")
    sources = result.get("sources", [])
    entities = result.get("entities_mentioned", [])
    local_n = result.get("num_local_results", 0)
    global_n = result.get("num_global_results", 0)

    st.subheader("Question")
    st.write(query)

    st.subheader("Answer")
    st.write(answer)

    st.subheader("Sources")
    render_sources(sources)

    st.subheader("Entities Mentioned")
    if entities:
        st.write(", ".join(entities[:10]))
    else:
        st.write("None")

    st.subheader("Retrieval Stats")
    st.write(f"Local results: {local_n}")
    st.write(f"Global results: {global_n}")


def main():
    st.set_page_config(page_title="SemRAG Ambedkar Q&A", layout="wide")
    st.title("SemRAG: Ambedkar Q&A")
    st.caption("Semantic RAG with Local + Global Graph Retrieval (SemRAG paper)")

    pipeline = load_pipeline()

    # Sidebar controls
    st.sidebar.header("Controls")
    
    # File upload section
    st.sidebar.markdown("### Upload PDF Document")
    uploaded_file = st.sidebar.file_uploader(
        "Choose a PDF file",
        type=['pdf'],
        help="Upload a PDF document to process. This will replace the default document."
    )
    
    if uploaded_file is not None:
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            tmp_path = tmp_file.name
        
        st.sidebar.success(f"File uploaded: {uploaded_file.name}")
        
        if st.sidebar.button("Process Uploaded Document"):
            with st.spinner(f"Processing {uploaded_file.name}..."):
                try:
                    pipeline.process_documents(pdf_path=tmp_path, force_reprocess=True)
                    st.sidebar.success("Document processed successfully!")
                except Exception as e:
                    st.sidebar.error(f"Failed to process document: {e}")
    
    if st.sidebar.button("Process documents / refresh cache"):
        with st.spinner("Processing documents..."):
            try:
                pipeline.process_documents(force_reprocess=False)
                st.sidebar.success("Documents processed and cached.")
            except Exception as e:
                st.sidebar.error(f"Failed to process documents: {e}")

    ready = ensure_ready(pipeline)
    if not ready:
        st.stop()

    demo_queries = [
        "What is the caste system according to Ambedkar?",
        "What are Ambedkar's views on democracy?",
        "Explain Ambedkar's concept of social justice.",
        "What are Ambedkar's views on the annihilation of caste?",
        "What does Ambedkar say about untouchability?",
        "What are Ambedkar's thoughts on religion and conversion to Buddhism?",
        "What are Ambedkar's views on women's rights and equality?",
        "What does Ambedkar say about education and its importance?",
    ]

    st.sidebar.markdown("### Demo Questions")
    selected_demo = st.sidebar.selectbox("Pick a demo question", ["(none)"] + demo_queries)

    st.sidebar.markdown("### Custom Question")
    custom_query = st.sidebar.text_area("Ask anything about Ambedkar's works", height=120)

    if st.sidebar.button("Run Query"):
        query = custom_query.strip() if custom_query.strip() else selected_demo if selected_demo != "(none)" else ""
        if not query:
            st.warning("Please enter a question or pick a demo question.")
        else:
            run_query(pipeline, query)

    # Main area hint
    if selected_demo != "(none)" and not custom_query.strip():
        st.info(f"Selected demo question: {selected_demo}")
    elif custom_query.strip():
        st.info("Custom question ready. Click 'Run Query' in the sidebar.")
    else:
        st.info("Pick a demo question or enter a custom question, then click 'Run Query'.")


if __name__ == "__main__":
    main()

