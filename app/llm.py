"""
Minimal LiteLLM wrapper for LightLLM gateway.
Only uses chat completions as per gateway constraints.
"""
import logging
from typing import List, Dict, Any, Optional
from litellm import acompletion
from litellm.exceptions import APIConnectionError, RateLimitError

from app.config import settings
from app.prompts import get_system_prompt

logger = logging.getLogger(__name__)


class SimpleLLMWrapper:
    """Simple wrapper for LiteLLM with LightLLM gateway."""
    
    def __init__(self):
        self.model = settings.LITELLM_MODEL
        self.base_url = settings.LITELLM_BASE_URL
        self.api_key = settings.LITELLM_API_KEY
        
        # Validate
        if not self.api_key or self.api_key == "your_lightllm_key":
            logger.warning("Please set LITELLM_API_KEY in .env file")
    
    async def generate(
        self,
        question: str,
        context: str = "",
        grade: Optional[int] = None,
        temperature: float = 0.3
    ) -> Dict[str, Any]:
        """
        Generate response using LightLLM gateway.
        
        Args:
            question: User's question
            context: Retrieved curriculum context
            grade: Student's grade level
            temperature: LLM temperature
            
        Returns:
            Dictionary with answer and metadata
        """
        try:
            # Prepare messages
            system_prompt = get_system_prompt(grade, context)
            
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": question}
            ]
            
            # Call LiteLLM
            response = await acompletion(
                model=self.model,
                messages=messages,
                api_base=self.base_url,
                api_key=self.api_key,
                custom_llm_provider="openai",
                temperature=temperature,
                max_tokens=2048,
                timeout=60
            )
            
            # Extract response
            answer = response.choices[0].message.content
            
            return {
                "answer": answer,
                "model": self.model,
                "usage": {
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                    "total_tokens": response.usage.total_tokens
                },
                "success": True
            }
            
        except APIConnectionError as e:
            logger.error(f"Connection error: {e}")
            return {
                "answer": "I'm having trouble connecting. Please try again.",
                "success": False,
                "error": "Connection failed"
            }
        except Exception as e:
            logger.error(f"Generation error: {e}")
            return {
                "answer": "An error occurred. Please try again.",
                "success": False,
                "error": str(e)
            }