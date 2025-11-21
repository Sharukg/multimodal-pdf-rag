"""
Image Embedder: Creates embeddings for images using CLIP
Uses openai/clip-vit-base-patch32 model
"""

from transformers import CLIPProcessor, CLIPModel
from PIL import Image
from typing import List
import torch
import config


class ImageEmbedder:
    def __init__(self):
        """
        Initialize the CLIP model for image embeddings
        """
        print(f"Loading image embedding model: {config.IMAGE_EMBEDDING_MODEL}")
        self.model = CLIPModel.from_pretrained(config.IMAGE_EMBEDDING_MODEL)
        self.processor = CLIPProcessor.from_pretrained(config.IMAGE_EMBEDDING_MODEL)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        print(f"Image embedding model loaded successfully on {self.device}")
    
    def embed_images(self, image_paths: List[str]) -> List[List[float]]:
        """
        Create embeddings for a list of images
        
        Args:
            image_paths: List of paths to image files
            
        Returns:
            List of embedding vectors
        """
        embeddings = []
        
        try:
            for image_path in image_paths:
                embedding = self.embed_single_image(image_path)
                if embedding:
                    embeddings.append(embedding)
        
        except Exception as e:
            print(f"Error creating image embeddings: {e}")
        
        return embeddings
    
    def embed_single_image(self, image_path: str) -> List[float]:
        """
        Create embedding for a single image
        
        Args:
            image_path: Path to image file
            
        Returns:
            Embedding vector
        """
        try:
            # Load and process image
            image = Image.open(image_path).convert("RGB")
            inputs = self.processor(images=image, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # Generate embedding
            with torch.no_grad():
                image_features = self.model.get_image_features(**inputs)
            
            # Normalize and convert to list
            embedding = image_features.cpu().numpy()[0]
            return embedding.tolist()
        
        except Exception as e:
            print(f"Error creating image embedding for {image_path}: {e}")
            return []
    
    def embed_text_query(self, query: str) -> List[float]:
        """
        Create embedding for a text query (for image retrieval)
        
        Args:
            query: Text query string
            
        Returns:
            Embedding vector
        """
        try:
            inputs = self.processor(text=[query], return_tensors="pt", padding=True)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                text_features = self.model.get_text_features(**inputs)
            
            embedding = text_features.cpu().numpy()[0]
            return embedding.tolist()
        
        except Exception as e:
            print(f"Error creating text embedding for query: {e}")
            return []