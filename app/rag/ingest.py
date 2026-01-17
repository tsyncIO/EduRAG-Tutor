"""
Simplified curriculum ingestion.
Focuses on getting the job done with minimal complexity.
"""
import os
import logging
from pathlib import Path
from typing import List
import hashlib

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

from app.config import settings

logger = logging.getLogger(__name__)


class SimpleIngestor:
    """Simple but effective curriculum ingestor."""
    
    def __init__(self):
        self.data_path = Path(settings.CURRICULUM_PATH)
        self.vector_store_path = Path(settings.VECTOR_STORE_PATH)
        
        # Create directories
        self.data_path.mkdir(parents=True, exist_ok=True)
        self.vector_store_path.mkdir(parents=True, exist_ok=True)
        
        # Initialize embeddings
        self.embeddings = HuggingFaceEmbeddings(
            model_name=settings.EMBEDDINGS_MODEL,
            model_kwargs={'device': 'cpu'}
        )
        
        # Initialize text splitter
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
    
    def load_documents(self) -> List[Document]:
        """Load all curriculum documents."""
        documents = []
        
        for file_path in self.data_path.glob("*"):
            if file_path.suffix.lower() in [".pdf", ".txt", ".md"]:
                try:
                    if file_path.suffix.lower() == ".pdf":
                        loader = PyPDFLoader(str(file_path))
                    else:
                        loader = TextLoader(str(file_path), encoding='utf-8')
                    
                    loaded = loader.load()
                    
                    # Add metadata
                    for doc in loaded:
                        doc.metadata.update({
                            "source": file_path.name,
                            "file_type": file_path.suffix.lower(),
                            "file_hash": self._get_file_hash(file_path)
                        })
                        
                        # Try to extract grade from filename
                        self._extract_metadata(doc, file_path.name)
                    
                    documents.extend(loaded)
                    logger.info(f"Loaded {len(loaded)} docs from {file_path.name}")
                    
                except Exception as e:
                    logger.error(f"Error loading {file_path}: {e}")
        
        return documents
    
    def _extract_metadata(self, doc: Document, filename: str):
        """Extract grade and topic from filename."""
        # Simple pattern: GradeX_Topic_Description.ext
        import re
        
        # Look for grade
        grade_match = re.search(r'grade[\s_]?(\d+)', filename.lower())
        if grade_match:
            doc.metadata["grade"] = int(grade_match.group(1))
        
        # Extract topic (text after first underscore)
        if "_" in filename:
            parts = filename.split("_")
            if len(parts) > 1:
                # Remove extension
                topic = parts[1].split(".")[0]
                doc.metadata["topic"] = topic.replace("-", " ")
    
    def _get_file_hash(self, file_path: Path) -> str:
        """Calculate file hash."""
        try:
            with open(file_path, 'rb') as f:
                return hashlib.md5(f.read()).hexdigest()[:16]
        except:
            return "unknown"
    
    def ingest(self):
        """Main ingestion pipeline."""
        logger.info("Starting ingestion...")
        
        # Load documents
        documents = self.load_documents()
        
        if not documents:
            logger.warning(f"No documents found in {self.data_path}")
            print(f"📁 Please add curriculum files to {self.data_path.absolute()}")
            print("   Supported formats: PDF, TXT, MD")
            return
        
        # Split documents
        chunks = self.text_splitter.split_documents(documents)
        logger.info(f"Split into {len(chunks)} chunks")
        
        # Create vector store
        vector_store = Chroma.from_documents(
            documents=chunks,
            embedding=self.embeddings,
            persist_directory=str(self.vector_store_path),
            collection_name="math_curriculum"
        )
        
        # Persist
        vector_store.persist()
        
        # Print stats
        self._print_stats(chunks)
        
        logger.info("✅ Ingestion complete!")
        return vector_store
    
    def _print_stats(self, chunks):
        """Print ingestion statistics."""
        print("\n" + "="*50)
        print("📊 INGESTION STATISTICS")
        print("="*50)
        print(f"Total chunks: {len(chunks)}")
        
        # Count by grade
        grades = {}
        for chunk in chunks:
            grade = chunk.metadata.get("grade", "unknown")
            grades[grade] = grades.get(grade, 0) + 1
        
        print("\nChunks by grade:")
        for grade, count in sorted(grades.items()):
            print(f"  Grade {grade}: {count} chunks")
        
        print(f"\nVector store saved to: {self.vector_store_path.absolute()}")
        print("="*50)