"""
PDF Processor: Orchestrates the entire multi-modal RAG pipeline
"""

from extractors.text_extractor import TextExtractor
from extractors.table_extractor import TableExtractor
from extractors.image_extractor import ImageExtractor
from extractors.ocr_extractor import OCRExtractor
from embeddings.text_embedder import TextEmbedder
from embeddings.image_embedder import ImageEmbedder
from database.vector_store import VectorStore
from retrieval.retriever import Retriever
from generation.llm_generator import LLMGenerator
from typing import Dict, List, Tuple


class PDFProcessor:
    def __init__(self):
        """
        Initialize all components of the pipeline
        """
        print("Initializing PDF Processor...")
        
        # Initialize extractors
        self.text_extractor = TextExtractor()
        self.table_extractor = TableExtractor()
        self.image_extractor = ImageExtractor()
        self.ocr_extractor = OCRExtractor()
        
        # Initialize embedders
        self.text_embedder = TextEmbedder()
        self.image_embedder = ImageEmbedder()
        
        # Initialize vector store
        self.vector_store = VectorStore()
        
        # Initialize retriever
        self.retriever = Retriever(
            self.vector_store,
            self.text_embedder,
            self.image_embedder
        )
        
        # Initialize LLM generator
        self.llm_generator = LLMGenerator()
        
        print("PDF Processor initialized successfully")
    
    def process_pdf(self, pdf_path: str) -> Dict:
        """
        Process PDF through the entire pipeline
        
        Args:
            pdf_path: Path to PDF file
            
        Returns:
            Dictionary with processing statistics
        """
        print(f"Processing PDF: {pdf_path}")
        
        # Clear previous data
        self.vector_store.clear_collections()
        self.image_extractor.cleanup_extracted_images()
        
        # Step 1: Extract all content
        print("Step 1: Extracting content...")
        text_chunks = self.text_extractor.extract_text_from_pdf(pdf_path)
        table_chunks = self.table_extractor.extract_tables_from_pdf(pdf_path)
        image_data = self.image_extractor.extract_images_from_pdf(pdf_path)
        ocr_chunks = self.ocr_extractor.extract_ocr_from_pdf(pdf_path)
        
        print(f"Extracted: {len(text_chunks)} text chunks, {len(table_chunks)} table chunks, "
              f"{len(image_data)} images, {len(ocr_chunks)} OCR chunks")
        
        # Step 2: OCR on images (optional - for charts with text)
        print("Step 2: Performing OCR on images...")
        image_ocr_chunks = []
        for img in image_data:
            ocr_result = self.ocr_extractor.ocr_image(img['image_path'], img['page'])
            if ocr_result:
                image_ocr_chunks.append(ocr_result)
        
        print(f"OCR on images: {len(image_ocr_chunks)} chunks")
        
        # Step 3: Combine all text-based chunks
        all_text_chunks = text_chunks + table_chunks + ocr_chunks + image_ocr_chunks
        
        # Step 4: Create embeddings
        print("Step 3: Creating embeddings...")
        
        # Text embeddings
        if all_text_chunks:
            texts = [chunk['text'] for chunk in all_text_chunks]
            text_embeddings = self.text_embedder.embed_texts(texts)
            self.vector_store.add_text_embeddings(all_text_chunks, text_embeddings)
        
        # Image embeddings
        if image_data:
            image_paths = [img['image_path'] for img in image_data]
            image_embeddings = self.image_embedder.embed_images(image_paths)
            self.vector_store.add_image_embeddings(image_data, image_embeddings)
        
        print("Embeddings created and stored in vector database")
        
        # Get statistics
        counts = self.vector_store.get_collection_counts()
        
        stats = {
            'text_chunks': len(text_chunks),
            'table_chunks': len(table_chunks),
            'ocr_chunks': len(ocr_chunks) + len(image_ocr_chunks),
            'images': len(image_data),
            'total_items': counts['text_count'] + counts['image_count']
        }
        
        return stats
    
    def answer_question(self, question: str) -> Tuple[str, List[int], List[str]]:
        """
        Answer a question based on the processed PDF
        
        Args:
            question: User's question
            
        Returns:
            Tuple of (answer, source_pages, image_paths)
        """
        print(f"Answering question: {question}")
        
        # Step 1: Retrieve relevant chunks
        text_chunks, image_paths, source_pages = self.retriever.retrieve(question)
        
        print(f"Retrieved: {len(text_chunks)} text chunks, {len(image_paths)} images "
              f"from pages: {source_pages}")
        
        # Step 2: Format context
        context = self.retriever.format_context(text_chunks)
        
        # Step 3: Generate answer
        answer = self.llm_generator.generate_answer(question, context)
        
        return answer, source_pages, image_paths