"""
PDF Loader for extracting text from PDF documents.
"""

import logging
from typing import Optional
import pypdf

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PDFLoader:
    """Load and extract text from PDF files."""
    
    def __init__(self, pdf_path: str):
        """
        Initialize PDF loader.
        
        Args:
            pdf_path: Path to PDF file
        """
        self.pdf_path = pdf_path
    
    def load(self) -> str:
        """
        Load text from PDF file.
        
        Returns:
            Extracted text from PDF
        """
        logger.info(f"Loading PDF from {self.pdf_path}")
        
        try:
            text = ""
            with open(self.pdf_path, 'rb') as file:
                pdf_reader = pypdf.PdfReader(file)
                total_pages = len(pdf_reader.pages)
                logger.info(f"PDF has {total_pages} pages")
                
                for page_num, page in enumerate(pdf_reader.pages):
                    page_text = page.extract_text()
                    text += page_text + "\n"
                    
                    if (page_num + 1) % 10 == 0:
                        logger.info(f"Processed {page_num + 1}/{total_pages} pages")
                
                logger.info(f"Extracted {len(text)} characters from PDF")
                return text
                
        except Exception as e:
            logger.error(f"Error loading PDF: {e}")
            raise

