"""
Main entry point for Multi-Modal RAG PDF Q&A System
"""

from pdf_processor import PDFProcessor
from ui.gradio_interface import GradioInterface


def main():
    """
    Initialize and launch the application
    """
    print("=" * 60)
    print("Multi-Modal RAG PDF Question-Answer System")
    print("=" * 60)
    print()
    
    # Initialize PDF processor
    pdf_processor = PDFProcessor()
    
    # Create Gradio interface
    gradio_ui = GradioInterface(pdf_processor)
    interface = gradio_ui.create_interface()
    
    # Launch interface
    print("\n" + "=" * 60)
    print("Starting Gradio interface...")
    print("=" * 60)
    
    interface.launch(
        share=False,
        server_name="127.0.0.1",
        server_port=7860,
        show_error=True
    )


if __name__ == "__main__":
    main()