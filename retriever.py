"""
Retriever: Handles multi-modal retrieval from vector store
"""

from typing import Dict, List, Tuple
import config


class Retriever:
    def __init__(self, vector_store, text_embedder, image_embedder):
        """
        Initialize retriever with vector store and embedders
        
        Args:
            vector_store: VectorStore instance
            text_embedder: TextEmbedder instance
            image_embedder: ImageEmbedder instance
        """
        self.vector_store = vector_store
        self.text_embedder = text_embedder
        self.image_embedder = image_embedder
        self.top_k_text = config.TOP_K_TEXT
        self.top_k_images = config.TOP_K_IMAGES
    
    def retrieve(self, query: str) -> Tuple[List[Dict], List[str], List[int]]:
        """
        Retrieve relevant text and image chunks for a query
        
        Args:
            query: User's question
            
        Returns:
            Tuple of (text_results, image_paths, source_pages)
        """
        # Create embeddings for the query
        text_query_embedding = self.text_embedder.embed_single_text(query)
        image_query_embedding = self.image_embedder.embed_text_query(query)
        
        # Retrieve from text collection
        text_results = self.vector_store.query_text_embeddings(
            text_query_embedding,
            top_k=self.top_k_text
        )
        
        # Retrieve from image collection
        image_results = self.vector_store.query_image_embeddings(
            image_query_embedding,
            top_k=self.top_k_images
        )
        
        # Process text results
        text_chunks = []
        source_pages = set()
        
        if text_results['documents'] and text_results['documents'][0]:
            for i, doc in enumerate(text_results['documents'][0]):
                metadata = text_results['metadatas'][0][i]
                text_chunks.append({
                    'text': doc,
                    'page': metadata['page'],
                    'type': metadata['type']
                })
                source_pages.add(metadata['page'])
        
        # Process image results
        image_paths = []
        
        if image_results['documents'] and image_results['documents'][0]:
            for i, doc in enumerate(image_results['documents'][0]):
                metadata = image_results['metadatas'][0][i]
                image_paths.append(metadata['image_path'])
                source_pages.add(metadata['page'])
        
        # Sort source pages
        source_pages = sorted(list(source_pages))
        
        return text_chunks, image_paths, source_pages
    
    def format_context(self, text_chunks: List[Dict]) -> str:
        """
        Format retrieved text chunks into a context string
        
        Args:
            text_chunks: List of text chunks with metadata
            
        Returns:
            Formatted context string
        """
        context_parts = []
        
        for chunk in text_chunks:
            page = chunk['page']
            text = chunk['text']
            chunk_type = chunk['type']
            
            context_parts.append(f"[Page {page}] ({chunk_type}): {text}")
        
        return "\n\n".join(context_parts)