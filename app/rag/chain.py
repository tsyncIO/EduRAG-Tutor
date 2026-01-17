"""
Simple RAG chain using LangChain Expression Language (LCEL).
Modern, clean, and easy to understand.
"""
import logging
from typing import Dict, Any, Optional
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda

from app.llm import SimpleLLMWrapper
from app.rag.retriever import ModernRetriever
from app.config import settings

logger = logging.getLogger(__name__)


class SimpleRAGChain:
    """
    Simple but modern RAG chain using LCEL.
    Combines retrieval and generation in a clean pipeline.
    """
    
    def __init__(self):
        self.retriever = ModernRetriever()
        self.llm = SimpleLLMWrapper()
        
        # Build the LCEL chain
        self.chain, self.prompt_template, self.format_context = self._build_chain()
        
        logger.info("SimpleRAGChain initialized")
    
    def _build_chain(self):
        """
        Build RAG chain using LangChain Expression Language.
        This is the modern way to build chains in LangChain.
        """
        # Step 1: Define how to format context
        def format_context(retrieval_result: Dict[str, Any]) -> str:
            """Format retrieved chunks into context string."""
            if not retrieval_result.get("chunks"):
                return "No relevant curriculum found."
            
            formatted = []
            for i, chunk in enumerate(retrieval_result["chunks"], 1):
                content = chunk["content"]
                metadata = chunk.get("metadata", {})
                
                # Build source info
                source_info = []
                if metadata.get("grade"):
                    source_info.append(f"Grade {metadata['grade']}")
                if metadata.get("topic"):
                    source_info.append(metadata["topic"])
                
                source_str = " - ".join(source_info) if source_info else "Curriculum"
                
                formatted.append(
                    f"[Source {i}: {source_str}]\n"
                    f"{content}\n"
                )
            
            return "\n".join(formatted)
        
        # Step 2: Build the prompt template
        prompt_template = ChatPromptTemplate.from_messages([
            ("system", """You are a primary school math tutor. Follow these rules:
1. Use ONLY the provided curriculum context.
2. If context is insufficient, say: "I need to check the curriculum for this."
3. Explain step by step in simple language.
4. Ask a guiding question before giving full solutions.
5. Use grade-appropriate language.

Curriculum Context:
{context}

Now answer the student's question:"""),
            ("human", "{question}")
        ])
        
        # Step 3: Create a simple chain that will be called with async in answer()
        # Note: We avoid complex LCEL chains with async operations
        # Instead, we handle retrieval and generation directly in the answer() method
        def simple_chain_processor(x: Dict[str, Any]) -> Dict[str, Any]:
            """Simple synchronous processor - actual async work happens in answer()."""
            return x
        
        chain = RunnableLambda(simple_chain_processor)
        
        return chain, prompt_template, format_context
    
    def _format_final_response(self, llm_response: Dict[str, Any]) -> Dict[str, Any]:
        """Format the final response with metadata."""
        return {
            "answer": llm_response.get("answer", "Error generating response"),
            "model": llm_response.get("model"),
            "success": llm_response.get("success", False),
            "error": llm_response.get("error"),
            "usage": llm_response.get("usage")
        }
    
    async def answer(self, question: str, grade: Optional[int] = None) -> Dict[str, Any]:
        """
        Main method to answer a question.
        
        Args:
            question: User's question
            grade: Student's grade level
            
        Returns:
            Complete answer with metadata
        """
        try:
            # Step 1: Retrieve relevant context
            retrieval_result = await self.retriever.retrieve(question, grade)
            logger.info(f"Retrieved {len(retrieval_result.get('chunks', []))} chunks")
            
            context = self.format_context(retrieval_result)
            logger.info(f"Formatted context length: {len(context)} chars")
            logger.debug(f"Context preview: {context[:200]}...")
            
            # Step 2: Generate answer using LLM
            llm_response = await self.llm.generate(
                question=question,
                context=context,
                grade=grade
            )
            logger.info(f"LLM response success: {llm_response.get('success')}")
            
            # Step 3: Format final response
            return {
                **self._format_final_response(llm_response),
                "sources": retrieval_result.get("sources", []),
                "context_used": len(retrieval_result.get("chunks", [])) > 0,
                "retrieval_metadata": {
                    "query_count": retrieval_result.get("query_count", 1),
                    "total_candidates": retrieval_result.get("total_candidates", 0)
                }
            }
            
        except Exception as e:
            logger.error(f"RAG chain failed: {e}")
            return {
                "answer": "I encountered an error. Please try again.",
                "success": False,
                "error": str(e),
                "sources": [],
                "context_used": False
            }


# Global instance
rag_chain = SimpleRAGChain()