"""
Configuration file for Multi-Modal RAG PDF Q&A System
"""
'''
import os

# API Configuration
GROQ_API_KEY = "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"
GROQ_MODEL = "llama-3.3-70b-versatile"

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
UPLOAD_DIR = os.path.join(DATA_DIR, "uploads")
EXTRACTED_IMAGES_DIR = os.path.join(DATA_DIR, "extracted_images")
CHROMA_DB_DIR = os.path.join(DATA_DIR, "chroma_db")

# Embedding Models
TEXT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
IMAGE_EMBEDDING_MODEL = "openai/clip-vit-base-patch32"

# ChromaDB Collections
TEXT_COLLECTION_NAME = "text_embeddings"
IMAGE_COLLECTION_NAME = "image_embeddings"

# Chunking Parameters
CHUNK_SIZE = 500  # characters per chunk
CHUNK_OVERLAP = 100  # overlap between chunks

# Image Filtering
MIN_IMAGE_SIZE = 10000  # minimum pixels (width * height) to keep an image

# Retrieval Parameters
TOP_K_TEXT = 5  # number of text chunks to retrieve
TOP_K_IMAGES = 3  # number of images to retrieve

# Generation Parameters
MAX_TOKENS = 1024
TEMPERATURE = 0.3

# Tesseract Configuration
TESSERACT_CONFIG = '--oem 3 --psm 6'  # OCR Engine Mode 3, Page Segmentation Mode 6

# pdf2image Configuration
PDF2IMAGE_DPI = 200  # DPI for image extraction

# OCR DPI Configuration
OCR_DPI = 300  # Higher DPI for better OCR accuracy

# Create directories if they don't exist
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(EXTRACTED_IMAGES_DIR, exist_ok=True)
os.makedirs(CHROMA_DB_DIR, exist_ok=True) 

'''