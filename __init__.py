"""
Smart Document Q&A Assistant

A powerful document question-answering system built with LangChain
that can understand and answer questions about any document.
"""

from .document_processor import DocumentProcessor
from .vector_store import VectorStoreManager
from .qa_chain import QuestionAnsweringChain, QAConfig
from .chat_interface import ChatInterface

__version__ = "1.0.0"
__author__ = "Smart Document Q&A Assistant"
__email__ = ""

__all__ = [
    "DocumentProcessor",
    "VectorStoreManager", 
    "QuestionAnsweringChain",
    "QAConfig",
    "ChatInterface"
]