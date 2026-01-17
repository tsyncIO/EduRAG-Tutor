"""
Modern hybrid retriever with basic multi-query expansion.
Simplified version that still uses industry patterns.
"""
import logging
from typing import List, Dict, Any, Optional
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

from app.config import settings

logger = logging.getLogger(__name__)


class ModernRetriever:
    """
    Modern retriever with hybrid search (dense + sparse).
    Simplified but still effective.
    """
    
    def __init__(self):
        # Initialize embeddings
        self.embeddings = HuggingFaceEmbeddings(
            model_name=settings.EMBEDDINGS_MODEL,
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )
        
        # Load vector store
        self.vector_store = self._load_vector_store()
        
        # Initialize BM25 if we have documents
        self.bm25_retriever = None
        self._init_bm25()
        
        logger.info("ModernRetriever initialized")
    
    def _load_vector_store(self):
        """Load or create vector store."""
        try:
            vector_store = Chroma(
                persist_directory=settings.VECTOR_STORE_PATH,
                embedding_function=self.embeddings,
                collection_name="math_curriculum"
            )
            
            # Test it works
            _ = vector_store.similarity_search("test", k=1)
            logger.info(f"Vector store loaded with {vector_store._collection.count()} chunks")
            return vector_store
            
        except Exception as e:
            logger.error(f"Error loading vector store: {e}")
            return None
    
    def _init_bm25(self):
        """Initialize BM25 retriever if we have documents."""
        if not self.vector_store:
            return
        
        try:
            # Get all documents for BM25
            all_docs = self.vector_store.get()["documents"]
            if all_docs:
                # Create simple documents for BM25
                docs = [Document(page_content=text) for text in all_docs]
                self.bm25_retriever = BM25Retriever.from_documents(
                    docs, 
                    k=settings.TOP_K * 2
                )
                logger.info("BM25 retriever initialized")
        except Exception as e:
            logger.warning(f"Could not initialize BM25: {e}")
    
    def expand_query(self, query: str) -> List[str]:
        """
        Simple query expansion for better retrieval.
        Generates 2 alternative phrasings.
        """
        # Simple rule-based expansion (in real version, use LLM)
        expansions = [query]
        
        # Add simpler version
        if "how" in query.lower():
            expansions.append(query.replace("How", "What is the way to"))
        
        # Add conceptual version
        if any(word in query.lower() for word in ["calculate", "solve", "find"]):
            expansions.append(f"Explain {query}")
        
        return list(set(expansions))[:2]  # Max 2 expansions
    
    async def retrieve(
        self, 
        query: str, 
        grade: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Hybrid retrieval with query expansion.
        
        Args:
            query: User's question
            grade: Filter by grade level
            
        Returns:
            Dictionary with retrieved chunks and metadata
        """
        if not self.vector_store:
            return {"chunks": [], "sources": []}
        
        try:
            # Step 1: Query expansion
            expanded_queries = self.expand_query(query)
            logger.debug(f"Expanded queries: {expanded_queries}")
            
            # Step 2: Perform hybrid search for each query
            all_results = []
            
            for q in expanded_queries:
                # Vector search (dense)
                logger.debug(f"Searching vector store for: {q[:50]}...")
                
                # Only filter by grade if explicitly requested AND documents have grade metadata
                # First search without filter to ensure we get results
                vector_results = self.vector_store.similarity_search_with_score(
                    q, 
                    k=settings.TOP_K * 2
                )
                logger.debug(f"Vector search returned {len(vector_results)} results")
                
                # Log top results for debugging
                for doc, score in vector_results[:3]:
                    logger.debug(f"  Score: {score:.4f}, Content: {doc.page_content[:50]}...")
                
                # BM25 search (sparse) if available
                if self.bm25_retriever:
                    try:
                        bm25_results = self.bm25_retriever.get_relevant_documents(q)
                        # Convert to same format
                        bm25_formatted = [(doc, 0.5) for doc in bm25_results]
                        all_results.extend(bm25_formatted)
                    except:
                        pass
                
                all_results.extend(vector_results)
            
            # Step 3: Deduplicate and sort by score
            unique_results = self._deduplicate_results(all_results)
            # Chroma returns distances (lower = better), so sort ascending
            unique_results.sort(key=lambda x: x[1], reverse=False)
            logger.debug(f"After dedup: {len(unique_results)} unique results")
            
            # Step 4: Filter by similarity threshold
            # For distance-based scores: lower is better, so use <= threshold
            # Convert threshold: 0.5 similarity ≈ 1.5 distance (more lenient)
            distance_threshold = 2.0 - settings.SIMILARITY_THRESHOLD  # e.g., 0.5 -> 1.5
            logger.debug(f"Distance threshold: {distance_threshold}")
            filtered = [
                (doc, score) for doc, score in unique_results 
                if score <= distance_threshold
            ]
            logger.debug(f"After filtering: {len(filtered)} results")
            
            # Step 5: Format results
            chunks = []
            sources = set()
            
            for doc, score in filtered[:settings.TOP_K]:
                chunk_data = {
                    "content": doc.page_content,
                    "score": float(score),
                    "metadata": doc.metadata
                }
                chunks.append(chunk_data)
                
                # Build source string
                if doc.metadata.get("grade") and doc.metadata.get("topic"):
                    sources.add(f"Grade {doc.metadata['grade']} - {doc.metadata['topic']}")
                elif doc.metadata.get("source"):
                    sources.add(doc.metadata["source"])
            
            return {
                "chunks": chunks,
                "sources": list(sources),
                "query_count": len(expanded_queries),
                "total_candidates": len(unique_results)
            }
            
        except Exception as e:
            logger.error(f"Retrieval failed: {e}")
            # Fallback to simple retrieval
            return await self._fallback_retrieval(query, grade)
    
    def _deduplicate_results(self, results):
        """Remove duplicate documents based on content hash."""
        seen = set()
        unique = []
        
        for doc, score in results:
            content_hash = hash(doc.page_content[:200])  # First 200 chars as ID
            
            if content_hash not in seen:
                seen.add(content_hash)
                unique.append((doc, score))
        
        return unique
    
    async def _fallback_retrieval(self, query, grade):
        """Simple fallback retrieval."""
        try:
            results = self.vector_store.similarity_search_with_score(
                query,
                k=settings.TOP_K,
                filter={"grade": grade} if grade else None
            )
            
            chunks = []
            sources = set()
            
            for doc, score in results:
                chunks.append({
                    "content": doc.page_content,
                    "score": float(score),
                    "metadata": doc.metadata
                })
                
                if doc.metadata.get("source"):
                    sources.add(doc.metadata["source"])
            
            return {
                "chunks": chunks,
                "sources": list(sources),
                "query_count": 1,
                "fallback_used": True
            }
        except Exception as e:
            logger.error(f"Fallback also failed: {e}")
            return {"chunks": [], "sources": []}