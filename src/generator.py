"""
Answer Generation Module
Generates answers using OpenAI LLM with retrieved context
"""
import logging
import os
from typing import Dict, List
from openai import OpenAI
from config.settings import OPENAI_API_KEY, LLM_MODEL

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize OpenAI client
if not OPENAI_API_KEY:
    logger.warning("OPENAI_API_KEY not set. Please configure it in .env file")
    client = None
else:
    client = OpenAI(api_key=OPENAI_API_KEY)


class AnswerGenerator:
    """
    Generates answers using LLM with retrieved context
    """
    
    SYSTEM_PROMPT = """You are a helpful assistant that answers questions based ONLY on the provided context.

IMPORTANT RULES:
1. Answer ONLY using information from the provided context
2. If the answer cannot be found in the context, clearly state: "I don't have information about that in the knowledge base."
3. Do NOT use your general knowledge or make up information
4. Be concise and direct
5. If relevant, mention which source the information came from"""
    
    @staticmethod
    def generate(
        question: str,
        context: str,
        model: str = LLM_MODEL,
        temperature: float = 0.3,
        max_tokens: int = 1000
    ) -> str:
        """
        Generate answer using LLM
        
        Args:
            question: User question
            context: Retrieved context
            model: LLM model to use
            temperature: Sampling temperature (0-1)
            max_tokens: Maximum tokens in response
            
        Returns:
            Generated answer
        """
        if not client:
            return "Error: OpenAI API key not configured. Please set OPENAI_API_KEY in .env file"
        
        logger.info(f"Generating answer for: {question[:60]}...")
        
        # Build messages
        messages = [
            {
                "role": "system",
                "content": AnswerGenerator.SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": f"""Context:
{context}

Question: {question}

Answer:"""
            }
        ]
        
        try:
            # Call OpenAI API
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens
            )
            
            answer = response.choices[0].message.content
            
            logger.info(f"✓ Answer generated successfully")
            logger.info(f"  Tokens used: {response.usage.total_tokens}")
            
            return answer
        
        except Exception as e:
            logger.error(f"Error calling OpenAI API: {e}")
            return f"Error generating answer: {str(e)}"
    
    @staticmethod
    def generate_with_metadata(
        question: str,
        context: str,
        sources: List[Dict],
        **kwargs
    ) -> Dict:
        """
        Generate answer with metadata
        
        Args:
            question: User question
            context: Retrieved context
            sources: Source information
            **kwargs: Additional arguments for generate()
            
        Returns:
            Dictionary with answer and metadata
        """
        answer = AnswerGenerator.generate(question, context, **kwargs)
        
        return {
            "answer": answer,
            "sources": sources,
            "question": question,
            "context_used": bool(context.strip() and context != "No relevant information found in the knowledge base.")
        }


def generate_answer(question: str, context: str, sources: List[Dict] = None) -> Dict:
    """
    Convenience function to generate an answer
    
    Args:
        question: User question
        context: Retrieved context
        sources: Source information
        
    Returns:
        Dictionary with answer and metadata
    """
    if sources is None:
        sources = []
    
    return AnswerGenerator.generate_with_metadata(question, context, sources)
