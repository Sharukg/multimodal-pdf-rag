"""
Vector Store: Manages ChromaDB collections for text and image embeddings
"""

import chromadb
from chromadb.config import Settings
from typing import List, Dict
import config


class VectorStore:
    def __init__(self):
        """
        Initialize ChromaDB client and collections
        """
        print("Initializing ChromaDB vector store...")
        
        # Initialize ChromaDB client with persistent storage
        self.client = chromadb.Client(Settings(
            persist_directory=config.CHROMA_DB_DIR,
            anonymized_telemetry=False
        ))
        
        # Create or get collections
        self.text_collection = self.client.get_or_create_collection(
            name=config.TEXT_COLLECTION_NAME,
            metadata={"description": "Text, table, and OCR embeddings"}
        )
        
        self.image_collection = self.client.get_or_create_collection(
            name=config.IMAGE_COLLECTION_NAME,
            metadata={"description": "Image and chart embeddings"}
        )
        
        print("Vector store initialized successfully")
    
    def add_text_embeddings(self, chunks: List[Dict], embeddings: List[List[float]]):
        """
        Add text/table/OCR embeddings to the text collection
        
        Args:
            chunks: List of text chunks with metadata
            embeddings: Corresponding embedding vectors
        """
        try:
            if not chunks or not embeddings:
                return
            
            ids = [f"text_{i}" for i in range(len(chunks))]
            documents = [chunk['text'] for chunk in chunks]
            metadatas = [
                {
                    'page': chunk['page'],
                    'type': chunk['type']
                }
                for chunk in chunks
            ]
            
            self.text_collection.add(
                ids=ids,
                embeddings=embeddings,
                documents=documents,
                metadatas=metadatas
            )
            
            print(f"Added {len(chunks)} text embeddings to vector store")
        
        except Exception as e:
            print(f"Error adding text embeddings: {e}")
    
    def add_image_embeddings(self, image_data: List[Dict], embeddings: List[List[float]]):
        """
        Add image embeddings to the image collection
        
        Args:
            image_data: List of image metadata
            embeddings: Corresponding embedding vectors
        """
        try:
            if not image_data or not embeddings:
                return
            
            ids = [f"image_{i}" for i in range(len(image_data))]
            documents = [img['image_path'] for img in image_data]
            metadatas = [
                {
                    'page': img['page'],
                    'type': img['type'],
                    'image_path': img['image_path']
                }
                for img in image_data
            ]
            
            self.image_collection.add(
                ids=ids,
                embeddings=embeddings,
                documents=documents,
                metadatas=metadatas
            )
            
            print(f"Added {len(image_data)} image embeddings to vector store")
        
        except Exception as e:
            print(f"Error adding image embeddings: {e}")
    
    def query_text_embeddings(self, query_embedding: List[float], top_k: int = 5) -> Dict:
        """
        Query text collection for similar embeddings
        
        Args:
            query_embedding: Query embedding vector
            top_k: Number of results to return
            
        Returns:
            Dictionary with results and metadata
        """
        try:
            results = self.text_collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k
            )
            return results
        
        except Exception as e:
            print(f"Error querying text embeddings: {e}")
            return {'documents': [[]], 'metadatas': [[]], 'distances': [[]]}
    
    def query_image_embeddings(self, query_embedding: List[float], top_k: int = 3) -> Dict:
        """
        Query image collection for similar embeddings
        
        Args:
            query_embedding: Query embedding vector
            top_k: Number of results to return
            
        Returns:
            Dictionary with results and metadata
        """
        try:
            results = self.image_collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k
            )
            return results
        
        except Exception as e:
            print(f"Error querying image embeddings: {e}")
            return {'documents': [[]], 'metadatas': [[]], 'distances': [[]]}
    
    def clear_collections(self):
        """
        Clear all data from both collections
        """
        try:
            self.client.delete_collection(config.TEXT_COLLECTION_NAME)
            self.client.delete_collection(config.IMAGE_COLLECTION_NAME)
            
            # Recreate collections
            self.text_collection = self.client.get_or_create_collection(
                name=config.TEXT_COLLECTION_NAME
            )
            self.image_collection = self.client.get_or_create_collection(
                name=config.IMAGE_COLLECTION_NAME
            )
            
            print("Vector store collections cleared")
        
        except Exception as e:
            print(f"Error clearing collections: {e}")
    
    def get_collection_counts(self) -> Dict[str, int]:
        """
        Get the number of items in each collection
        
        Returns:
            Dictionary with collection counts
        """
        try:
            text_count = self.text_collection.count()
            image_count = self.image_collection.count()
            
            return {
                'text_count': text_count,
                'image_count': image_count
            }
        except Exception as e:
            print(f"Error getting collection counts: {e}")
            return {'text_count': 0, 'image_count': 0}