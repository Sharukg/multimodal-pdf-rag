"""
Text Embedder: Creates embeddings for text, tables, and OCR content
Uses sentence-transformers all-MiniLM-L6-v2 model
"""

from sentence_transformers import SentenceTransformer
from typing import List
import config


class TextEmbedder:
    def __init__(self):
        """
        Initialize the text embedding model
        """
        print(f"Loading text embedding model: {config.TEXT_EMBEDDING_MODEL}")
        self.model = SentenceTransformer(config.TEXT_EMBEDDING_MODEL)
        print("Text embedding model loaded successfully")
    
    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """
        Create embeddings for a list of text strings
        
        Args:
            texts: List of text strings to embed
            
        Returns:
            List of embedding vectors
        """
        try:
            if not texts:
                return []
            
            embeddings = self.model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
            return embeddings.tolist()
        
        except Exception as e:
            print(f"Error creating text embeddings: {e}")
            return []
    
    def embed_single_text(self, text: str) -> List[float]:
        """
        Create embedding for a single text string
        
        Args:
            text: Text string to embed
            
        Returns:
            Embedding vector
        """
        try:
            embedding = self.model.encode(text, convert_to_numpy=True)
            return embedding.tolist()
        
        except Exception as e:
            print(f"Error creating text embedding: {e}")
            return []