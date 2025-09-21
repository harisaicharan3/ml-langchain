"""
Document processing module for loading and preparing documents for Q&A.
Supports multiple document formats and handles text extraction and chunking.
"""

import os
import tempfile
from typing import List, Dict, Any, Optional
from pathlib import Path

from langchain.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    TextLoader,
    UnstructuredHTMLLoader,
    UnstructuredMarkdownLoader
)
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
from langchain.document_loaders.base import BaseLoader

class DocumentProcessor:
    """Handles document loading, processing, and chunking for the Q&A system."""
    
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        """
        Initialize the document processor.
        
        Args:
            chunk_size: Size of each text chunk
            chunk_overlap: Overlap between chunks
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
        # Initialize text splitter
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
        
        # Supported file extensions and their loaders
        self.loader_mapping = {
            '.pdf': PyPDFLoader,
            '.docx': Docx2txtLoader,
            '.txt': TextLoader,
            '.html': UnstructuredHTMLLoader,
            '.htm': UnstructuredHTMLLoader,
            '.md': UnstructuredMarkdownLoader,
        }
    
    def load_document(self, file_path: str) -> List[Document]:
        """
        Load a document from file path.
        
        Args:
            file_path: Path to the document file
            
        Returns:
            List of Document objects
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        # Get file extension
        file_ext = file_path.suffix.lower()
        
        if file_ext not in self.loader_mapping:
            raise ValueError(f"Unsupported file type: {file_ext}")
        
        # Load the document
        loader_class = self.loader_mapping[file_ext]
        loader = loader_class(str(file_path))
        
        try:
            documents = loader.load()
            return documents
        except Exception as e:
            raise Exception(f"Error loading document: {str(e)}")
    
    def load_document_from_bytes(self, file_bytes: bytes, filename: str) -> List[Document]:
        """
        Load a document from bytes (useful for uploaded files).
        
        Args:
            file_bytes: Document content as bytes
            filename: Name of the file (used to determine type)
            
        Returns:
            List of Document objects
        """
        # Get file extension
        file_ext = Path(filename).suffix.lower()
        
        if file_ext not in self.loader_mapping:
            raise ValueError(f"Unsupported file type: {file_ext}")
        
        # Create temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix=file_ext) as tmp_file:
            tmp_file.write(file_bytes)
            tmp_file_path = tmp_file.name
        
        try:
            # Load the document
            documents = self.load_document(tmp_file_path)
            return documents
        finally:
            # Clean up temporary file
            os.unlink(tmp_file_path)
    
    def chunk_documents(self, documents: List[Document]) -> List[Document]:
        """
        Split documents into chunks for better processing.
        
        Args:
            documents: List of Document objects to chunk
            
        Returns:
            List of chunked Document objects
        """
        if not documents:
            return []
        
        # Split documents into chunks
        chunks = self.text_splitter.split_documents(documents)
        
        # Add metadata to chunks
        for i, chunk in enumerate(chunks):
            chunk.metadata.update({
                'chunk_id': i,
                'chunk_size': len(chunk.page_content),
                'total_chunks': len(chunks)
            })
        
        return chunks
    
    def process_document(self, file_path: str) -> Dict[str, Any]:
        """
        Complete document processing pipeline.
        
        Args:
            file_path: Path to the document file
            
        Returns:
            Dictionary with processed documents and metadata
        """
        # Load document
        documents = self.load_document(file_path)
        
        # Chunk documents
        chunks = self.chunk_documents(documents)
        
        # Calculate statistics
        total_chars = sum(len(doc.page_content) for doc in documents)
        total_chunks = len(chunks)
        avg_chunk_size = sum(len(chunk.page_content) for chunk in chunks) / total_chunks if total_chunks > 0 else 0
        
        return {
            'documents': documents,
            'chunks': chunks,
            'metadata': {
                'total_documents': len(documents),
                'total_chunks': total_chunks,
                'total_characters': total_chars,
                'average_chunk_size': avg_chunk_size,
                'file_path': file_path,
                'file_name': Path(file_path).name
            }
        }
    
    def process_document_from_bytes(self, file_bytes: bytes, filename: str) -> Dict[str, Any]:
        """
        Complete document processing pipeline from bytes.
        
        Args:
            file_bytes: Document content as bytes
            filename: Name of the file
            
        Returns:
            Dictionary with processed documents and metadata
        """
        # Load document
        documents = self.load_document_from_bytes(file_bytes, filename)
        
        # Chunk documents
        chunks = self.chunk_documents(documents)
        
        # Calculate statistics
        total_chars = sum(len(doc.page_content) for doc in documents)
        total_chunks = len(chunks)
        avg_chunk_size = sum(len(chunk.page_content) for chunk in chunks) / total_chunks if total_chunks > 0 else 0
        
        return {
            'documents': documents,
            'chunks': chunks,
            'metadata': {
                'total_documents': len(documents),
                'total_chunks': total_chunks,
                'total_characters': total_chars,
                'average_chunk_size': avg_chunk_size,
                'file_name': filename
            }
        }
    
    def get_supported_formats(self) -> List[str]:
        """Get list of supported file formats."""
        return list(self.loader_mapping.keys())
    
    def validate_file(self, file_path: str) -> bool:
        """
        Validate if a file can be processed.
        
        Args:
            file_path: Path to the file
            
        Returns:
            True if file can be processed, False otherwise
        """
        try:
            file_ext = Path(file_path).suffix.lower()
            return file_ext in self.loader_mapping
        except Exception:
            return False
    
    def get_document_preview(self, documents: List[Document], max_chars: int = 500) -> str:
        """
        Get a preview of the document content.
        
        Args:
            documents: List of Document objects
            max_chars: Maximum characters to show
            
        Returns:
            Preview text
        """
        if not documents:
            return "No content available"
        
        # Combine all document content
        full_content = "\n\n".join(doc.page_content for doc in documents)
        
        # Truncate if too long
        if len(full_content) > max_chars:
            return full_content[:max_chars] + "..."
        
        return full_content
    
    def extract_metadata(self, documents: List[Document]) -> Dict[str, Any]:
        """
        Extract metadata from documents.
        
        Args:
            documents: List of Document objects
            
        Returns:
            Dictionary with extracted metadata
        """
        metadata = {
            'total_documents': len(documents),
            'total_pages': 0,
            'sources': set(),
            'file_types': set(),
            'creation_dates': set(),
            'authors': set()
        }
        
        for doc in documents:
            doc_metadata = doc.metadata
            
            # Count pages
            if 'page' in doc_metadata:
                metadata['total_pages'] = max(metadata['total_pages'], doc_metadata['page'] + 1)
            
            # Collect sources
            if 'source' in doc_metadata:
                metadata['sources'].add(doc_metadata['source'])
            
            # Collect file types
            if 'file_type' in doc_metadata:
                metadata['file_types'].add(doc_metadata['file_type'])
            
            # Collect creation dates
            if 'creation_date' in doc_metadata:
                metadata['creation_dates'].add(doc_metadata['creation_date'])
            
            # Collect authors
            if 'author' in doc_metadata:
                metadata['authors'].add(doc_metadata['author'])
        
        # Convert sets to lists for JSON serialization
        metadata['sources'] = list(metadata['sources'])
        metadata['file_types'] = list(metadata['file_types'])
        metadata['creation_dates'] = list(metadata['creation_dates'])
        metadata['authors'] = list(metadata['authors'])
        
        return metadata
