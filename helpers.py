"""
Helper functions for the Multi-Modal RAG system
"""

import os
import shutil
from typing import List


def format_sources(source_pages: List[int]) -> str:
    """
    Format source pages into a readable string
    
    Args:
        source_pages: List of page numbers
        
    Returns:
        Formatted source string
    """
    if not source_pages:
        return "Sources: No sources found"
    
    # Sort and deduplicate
    pages = sorted(list(set(source_pages)))
    
    if len(pages) == 1:
        return f"Sources: Page {pages[0]}"
    else:
        page_list = ", ".join([f"Page {p}" for p in pages])
        return f"Sources: {page_list}"


def clear_directory(directory_path: str):
    """
    Clear all files in a directory
    
    Args:
        directory_path: Path to directory to clear
    """
    try:
        for filename in os.listdir(directory_path):
            file_path = os.path.join(directory_path, filename)
            if os.path.isfile(file_path):
                os.remove(file_path)
            elif os.path.isdir(file_path):
                shutil.rmtree(file_path)
    except Exception as e:
        print(f"Error clearing directory {directory_path}: {e}")


def validate_pdf(file_path: str) -> bool:
    """
    Validate if file is a PDF
    
    Args:
        file_path: Path to file
        
    Returns:
        True if valid PDF, False otherwise
    """
    if not file_path:
        return False
    
    if not os.path.exists(file_path):
        return False
    
    if not file_path.lower().endswith('.pdf'):
        return False
    
    return True


def get_file_size_mb(file_path: str) -> float:
    """
    Get file size in megabytes
    
    Args:
        file_path: Path to file
        
    Returns:
        File size in MB
    """
    try:
        size_bytes = os.path.getsize(file_path)
        size_mb = size_bytes / (1024 * 1024)
        return round(size_mb, 2)
    except Exception as e:
        print(f"Error getting file size: {e}")
        return 0.0