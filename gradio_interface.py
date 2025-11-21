"""
Gradio Interface for Multi-Modal RAG PDF Q&A System
"""

import os
import shutil
from typing import List, Tuple

import gradio as gr


import config
from utils.helpers import format_sources, validate_pdf, get_file_size_mb
from pdf_processor import PDFProcessor  


class GradioInterface:
    def __init__(self, pdf_processor):
        """
        Initialize Gradio interface

        Args:
            pdf_processor: PDFProcessor instance
        """
        self.pdf_processor = pdf_processor
        self.current_pdf: str | None = None
        self.chat_history: List[dict] = []

    def upload_pdf(self, file) -> Tuple[str, str]:
        """
        Handle PDF upload

        Args:
            file: Uploaded file object

        Returns:
            Tuple of (status_message, processing_status)
        """
        if file is None:
            return "⚠️ No file uploaded", "Ready"

        # Validate PDF (using filename)
        if not validate_pdf(file.name):
            return "❌ Invalid file. Please upload a PDF.", "Ready"

        try:
            # Get file info
            file_size = get_file_size_mb(file.name)
            file_name = os.path.basename(file.name)

            # Ensure upload directory exists
            os.makedirs(config.UPLOAD_DIR, exist_ok=True)

            # Copy to upload directory
            upload_path = os.path.join(config.UPLOAD_DIR, file_name)
            shutil.copy(file.name, upload_path)

            self.current_pdf = upload_path

            # Clear previous data
            self.chat_history = []

            return f"✅ Uploaded: {file_name} ({file_size} MB)", "Processing PDF..."

        except Exception as e:
            return f"❌ Error uploading file: {str(e)}", "Ready"

    def process_pdf(self) -> Tuple[str, str]:
        """
        Process the uploaded PDF

        Returns:
            Tuple of (processing_status, stats_message)
        """
        if not self.current_pdf:
            return "Ready", "No PDF uploaded"

        try:
            # Process PDF
            stats = self.pdf_processor.process_pdf(self.current_pdf)

            # Format stats safely with .get()
            stats_msg = f"""
📊 **Processing Complete**
- Text chunks: {stats.get('text_chunks', 0)}
- Table chunks: {stats.get('table_chunks', 0)}
- OCR chunks: {stats.get('ocr_chunks', 0)}
- Images: {stats.get('images', 0)}
- Total items in database: {stats.get('total_items', 0)}
            """

            return "✅ Ready for questions", stats_msg.strip()

        except Exception as e:
            return "❌ Error processing PDF", f"Error: {str(e)}"

    def ask_question(self, question: str, history: List[dict]) -> Tuple[List[dict], str]:
        """
        Handle user question

        Args:
            question: User's question
            history: Chat history (list of dicts with 'role' and 'content')

        Returns:
            Tuple of (updated_history, retrieved_images_html)
        """
        # Ensure history is a list
        if history is None:
            history = []
        # Empty question -> just return
        if not question or not question.strip():
            return history, ""

        # If no PDF uploaded, respond with a warning
        if not self.current_pdf:
            history.append({"role": "user", "content": question})
            history.append({
                "role": "assistant",
                "content": "⚠️ Please upload and process a PDF first."
            })
            return history, ""

        try:
            # Get answer and sources from your PDF processor
            answer, source_pages, image_paths = self.pdf_processor.answer_question(question)

            # Format answer with sources
            sources_str = format_sources(source_pages)
            full_answer = f"{answer}\n\n{sources_str}"

            # Update chat history in messages format
            history.append({"role": "user", "content": question})
            history.append({"role": "assistant", "content": full_answer})

            # Format retrieved images for display
            images_html = self._format_images_html(image_paths)

            # Store internally too (optional)
            self.chat_history = history

            return history, images_html

        except Exception as e:
            error_msg = f"❌ Error: {str(e)}"
            history.append({"role": "user", "content": question})
            history.append({"role": "assistant", "content": error_msg})
            return history, ""

    def _format_images_html(self, image_paths: List[str]) -> str:
        """
        Format retrieved images as HTML for display

        Args:
            image_paths: List of image file paths

        Returns:
            HTML string with images
        """
        if not image_paths:
            return ""

        html_parts = ['<div style="display: flex; flex-wrap: wrap; gap: 10px;">']

        for img_path in image_paths:
            if os.path.exists(img_path):
                html_parts.append(
                    f'<div style="border: 2px solid #ddd; padding: 5px; border-radius: 5px;">'
                    f'<img src="file/{img_path}" style="max-width: 300px; max-height: 300px;" />'
                    f'</div>'
                )

        html_parts.append('</div>')

        return ''.join(html_parts)

    def clear_chat(self) -> Tuple[List[dict], str]:
        """
        Clear chat history

        Returns:
            Tuple of (empty_history, empty_images)
        """
        self.chat_history = []
        return [], ""

    def create_interface(self) -> gr.Blocks:
        """
        Create Gradio interface

        Returns:
            Gradio Blocks interface
        """
        with gr.Blocks(title="Multi-Modal RAG PDF Q&A", theme=gr.themes.Soft()) as interface:
            gr.Markdown(
                """
                # 📄 Multi-Modal RAG PDF Question-Answer System
                Upload a PDF and ask questions based on its content (text, tables, images, and scanned pages).
                """
            )

            with gr.Row():
                with gr.Column(scale=1):
                    # PDF Upload Section
                    gr.Markdown("### 1️⃣ Upload PDF")
                    pdf_input = gr.File(
                        label="Select PDF File",
                        file_types=[".pdf"]
                    )
                    upload_status = gr.Textbox(
                        label="Upload Status",
                        value="Ready",
                        interactive=False
                    )

                    process_btn = gr.Button("🚀 Process PDF", variant="primary")

                    processing_status = gr.Textbox(
                        label="Processing Status",
                        value="Ready",
                        interactive=False
                    )

                    stats_display = gr.Markdown("No PDF processed yet")

                with gr.Column(scale=2):
                    # Chat Section
                    gr.Markdown("### 2️⃣ Ask Questions")
                    chatbot = gr.Chatbot(
                        label="Conversation",
                        height=400,
                        type="messages",  # ✅ new format
                    )

                    with gr.Row():
                        question_input = gr.Textbox(
                            label="Your Question",
                            placeholder="Ask a question about the PDF...",
                            scale=4
                        )
                        submit_btn = gr.Button("Send", variant="primary", scale=1)

                    clear_btn = gr.Button("🗑️ Clear Chat")

                    # Retrieved Images Section
                    gr.Markdown("### 📸 Retrieved Images")
                    retrieved_images = gr.HTML(label="Relevant Images")

            # Event handlers
            pdf_input.upload(
                fn=self.upload_pdf,
                inputs=[pdf_input],
                outputs=[upload_status, processing_status]
            )

            process_btn.click(
                fn=self.process_pdf,
                inputs=[],
                outputs=[processing_status, stats_display]
            )

            submit_btn.click(
                fn=self.ask_question,
                inputs=[question_input, chatbot],
                outputs=[chatbot, retrieved_images]
            ).then(
                lambda: "",
                None,
                question_input
            )

            question_input.submit(
                fn=self.ask_question,
                inputs=[question_input, chatbot],
                outputs=[chatbot, retrieved_images]
            ).then(
                lambda: "",
                None,
                question_input
            )

            clear_btn.click(
                fn=self.clear_chat,
                inputs=[],
                outputs=[chatbot, retrieved_images]
            )

        return interface



pdf_processor = PDFProcessor()
gradio_interface = GradioInterface(pdf_processor)
demo = gradio_interface.create_interface()  # Gradio CLI looks for this


if __name__ == "__main__":
    
    demo.launch()
