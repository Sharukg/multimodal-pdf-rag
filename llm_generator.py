"""
LLM Generator: Generates answers using Groq's LLaMA-3.3-70B model
"""

from groq import Groq
import config
import time


class LLMGenerator:
    def __init__(self):
        """
        Initialize Groq client
        """
        self.client = Groq(api_key=config.GROQ_API_KEY)
        self.model = config.GROQ_MODEL
        self.max_tokens = config.MAX_TOKENS
        self.temperature = config.TEMPERATURE
        self.max_retries = 3
        self.retry_delay = 2
    
    def generate_answer(self, query: str, context: str) -> str:
        """
        Generate answer using retrieved context
        
        Args:
            query: User's question
            context: Retrieved context from vector store
            
        Returns:
            Generated answer
        """
        # Create prompt
        prompt = self._create_prompt(query, context)
        
        # Generate with retry logic
        for attempt in range(self.max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {
                            "role": "system",
                            "content": "You are a helpful assistant that answers questions based on provided context from PDF documents. Always provide accurate, detailed answers based on the context. If the context doesn't contain enough information, say so."
                        },
                        {
                            "role": "user",
                            "content": prompt
                        }
                    ],
                    temperature=self.temperature,
                    max_tokens=self.max_tokens
                )
                
                answer = response.choices[0].message.content
                return answer
            
            except Exception as e:
                error_msg = str(e)
                
                # Handle rate limits
                if "rate_limit" in error_msg.lower():
                    if attempt < self.max_retries - 1:
                        print(f"Rate limit hit. Retrying in {self.retry_delay} seconds...")
                        time.sleep(self.retry_delay)
                        continue
                    else:
                        return "Error: Rate limit exceeded. Please try again in a moment."
                
                # Handle other API errors
                elif "api" in error_msg.lower() or "connection" in error_msg.lower():
                    if attempt < self.max_retries - 1:
                        print(f"API error. Retrying in {self.retry_delay} seconds...")
                        time.sleep(self.retry_delay)
                        continue
                    else:
                        return f"Error: Unable to generate answer due to API error. Please try again."
                
                # Unknown error
                else:
                    print(f"Error generating answer: {e}")
                    return f"Error: {str(e)}"
        
        return "Error: Maximum retries exceeded. Please try again."
    
    def _create_prompt(self, query: str, context: str) -> str:
        """
        Create prompt for LLM
        
        Args:
            query: User's question
            context: Retrieved context
            
        Returns:
            Formatted prompt
        """
        prompt = f"""Based on the following context from a PDF document, answer the question.

Context:
{context}

Question: {query}

Answer the question in detail based on the provided context. Be specific and accurate."""
        
        return prompt