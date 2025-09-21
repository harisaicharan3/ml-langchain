"""
Vector store management for document embeddings and similarity search.
Uses ChromaDB for efficient vector storage and retrieval.
"""

import os
import tempfile
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path

import chromadb
from chromadb.config import Settings
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import Chroma
from langchain.schema import Document
from langchain.embeddings.base import Embeddings

class VectorStoreManager:
    """Manages vector storage and retrieval for document embeddings."""
    
    def __init__(self, 
                 persist_directory: str = "./chroma_db",
                 embedding_model: str = "text-embedding-ada-002",
                 collection_name: str = "documents"):
        """
        Initialize the vector store manager.
        
        Args:
            persist_directory: Directory to persist the vector database
            embedding_model: OpenAI embedding model to use
            collection_name: Name of the collection in ChromaDB
        """
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        
        # Initialize embeddings
        self.embeddings = OpenAIEmbeddings(
            model=embedding_model,
            openai_api_key=os.getenv("OPENAI_API_KEY")
        )
        
        # Initialize ChromaDB client
        self.client = chromadb.PersistentClient(
            path=persist_directory,
            settings=Settings(
                anonymized_telemetry=False,
                allow_reset=True
            )
        )
        
        # Initialize vector store
        self.vector_store = None
        self._initialize_vector_store()
    
    def _initialize_vector_store(self):
        """Initialize the Chroma vector store."""
        try:
            self.vector_store = Chroma(
                client=self.client,
                collection_name=self.collection_name,
                embedding_function=self.embeddings,
                persist_directory=self.persist_directory
            )
        except Exception as e:
            print(f"Warning: Could not initialize existing vector store: {e}")
            # Create a new one
            self.vector_store = Chroma(
                collection_name=self.collection_name,
                embedding_function=self.embeddings,
                persist_directory=self.persist_directory
            )
    
    def add_documents(self, documents: List[Document]) -> List[str]:
        """
        Add documents to the vector store.
        
        Args:
            documents: List of Document objects to add
            
        Returns:
            List of document IDs
        """
        if not documents:
            return []
        
        try:
            # Add documents to vector store
            doc_ids = self.vector_store.add_documents(documents)
            
            # Persist the changes
            self.vector_store.persist()
            
            return doc_ids
        except Exception as e:
            raise Exception(f"Error adding documents to vector store: {str(e)}")
    
    def similarity_search(self, 
                         query: str, 
                         k: int = 4,
                         filter_dict: Optional[Dict] = None) -> List[Document]:
        """
        Perform similarity search on the vector store.
        
        Args:
            query: Search query
            k: Number of results to return
            filter_dict: Optional filter dictionary
            
        Returns:
            List of similar documents
        """
        try:
            if filter_dict:
                results = self.vector_store.similarity_search(
                    query, 
                    k=k, 
                    filter=filter_dict
                )
            else:
                results = self.vector_store.similarity_search(query, k=k)
            
            return results
        except Exception as e:
            raise Exception(f"Error performing similarity search: {str(e)}")
    
    def similarity_search_with_score(self, 
                                   query: str, 
                                   k: int = 4,
                                   filter_dict: Optional[Dict] = None) -> List[Tuple[Document, float]]:
        """
        Perform similarity search with scores.
        
        Args:
            query: Search query
            k: Number of results to return
            filter_dict: Optional filter dictionary
            
        Returns:
            List of tuples (document, score)
        """
        try:
            if filter_dict:
                results = self.vector_store.similarity_search_with_score(
                    query, 
                    k=k, 
                    filter=filter_dict
                )
            else:
                results = self.vector_store.similarity_search_with_score(query, k=k)
            
            return results
        except Exception as e:
            raise Exception(f"Error performing similarity search with score: {str(e)}")
    
    def get_relevant_documents(self, 
                              query: str, 
                              k: int = 4,
                              score_threshold: float = 0.7) -> List[Document]:
        """
        Get relevant documents with score filtering.
        
        Args:
            query: Search query
            k: Number of results to return
            score_threshold: Minimum similarity score
            
        Returns:
            List of relevant documents
        """
        try:
            # Get results with scores
            results_with_scores = self.similarity_search_with_score(query, k=k*2)
            
            # Filter by score threshold
            relevant_docs = [
                doc for doc, score in results_with_scores 
                if score >= score_threshold
            ]
            
            # Return top k results
            return relevant_docs[:k]
        except Exception as e:
            raise Exception(f"Error getting relevant documents: {str(e)}")
    
    def delete_documents(self, ids: List[str]) -> bool:
        """
        Delete documents from the vector store.
        
        Args:
            ids: List of document IDs to delete
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Delete from collection
            collection = self.client.get_collection(self.collection_name)
            collection.delete(ids=ids)
            
            # Persist changes
            self.vector_store.persist()
            
            return True
        except Exception as e:
            print(f"Error deleting documents: {e}")
            return False
    
    def clear_collection(self) -> bool:
        """
        Clear all documents from the collection.
        
        Returns:
            True if successful, False otherwise
        """
        try:
            # Delete the collection
            self.client.delete_collection(self.collection_name)
            
            # Reinitialize
            self._initialize_vector_store()
            
            return True
        except Exception as e:
            print(f"Error clearing collection: {e}")
            return False
    
    def get_collection_info(self) -> Dict[str, Any]:
        """
        Get information about the current collection.
        
        Returns:
            Dictionary with collection information
        """
        try:
            collection = self.client.get_collection(self.collection_name)
            count = collection.count()
            
            return {
                'collection_name': self.collection_name,
                'document_count': count,
                'persist_directory': self.persist_directory,
                'embedding_model': self.embeddings.model
            }
        except Exception as e:
            return {
                'collection_name': self.collection_name,
                'document_count': 0,
                'persist_directory': self.persist_directory,
                'embedding_model': self.embeddings.model,
                'error': str(e)
            }
    
    def search_by_metadata(self, 
                          metadata_filter: Dict[str, Any], 
                          k: int = 10) -> List[Document]:
        """
        Search documents by metadata filters.
        
        Args:
            metadata_filter: Dictionary of metadata filters
            k: Number of results to return
            
        Returns:
            List of matching documents
        """
        try:
            # Convert metadata filter to ChromaDB format
            where_clause = {}
            for key, value in metadata_filter.items():
                where_clause[key] = {"$eq": value}
            
            # Search with metadata filter
            results = self.vector_store.similarity_search(
                query="",  # Empty query for metadata-only search
                k=k,
                filter=where_clause
            )
            
            return results
        except Exception as e:
            raise Exception(f"Error searching by metadata: {str(e)}")
    
    def get_document_by_id(self, doc_id: str) -> Optional[Document]:
        """
        Get a specific document by ID.
        
        Args:
            doc_id: Document ID
            
        Returns:
            Document if found, None otherwise
        """
        try:
            collection = self.client.get_collection(self.collection_name)
            result = collection.get(ids=[doc_id])
            
            if result['ids']:
                # Reconstruct document from ChromaDB result
                doc_data = result['metadatas'][0]
                doc_content = result['documents'][0]
                
                return Document(
                    page_content=doc_content,
                    metadata=doc_data
                )
            
            return None
        except Exception as e:
            print(f"Error getting document by ID: {e}")
            return None
    
    def update_document(self, doc_id: str, document: Document) -> bool:
        """
        Update a document in the vector store.
        
        Args:
            doc_id: Document ID
            document: Updated document
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Delete old document
            self.delete_documents([doc_id])
            
            # Add updated document
            self.add_documents([document])
            
            return True
        except Exception as e:
            print(f"Error updating document: {e}")
            return False
    
    def export_collection(self, export_path: str) -> bool:
        """
        Export the collection to a file.
        
        Args:
            export_path: Path to save the export
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Get all documents
            collection = self.client.get_collection(self.collection_name)
            all_docs = collection.get()
            
            # Create export data
            export_data = {
                'collection_name': self.collection_name,
                'documents': all_docs['documents'],
                'metadatas': all_docs['metadatas'],
                'ids': all_docs['ids']
            }
            
            # Save to file
            import json
            with open(export_path, 'w', encoding='utf-8') as f:
                json.dump(export_data, f, indent=2, ensure_ascii=False)
            
            return True
        except Exception as e:
            print(f"Error exporting collection: {e}")
            return False
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get statistics about the vector store.
        
        Returns:
            Dictionary with statistics
        """
        try:
            collection = self.client.get_collection(self.collection_name)
            count = collection.count()
            
            # Get sample of documents for analysis
            sample_size = min(100, count)
            sample_docs = collection.get(limit=sample_size)
            
            # Calculate statistics
            total_chars = sum(len(doc) for doc in sample_docs['documents'])
            avg_doc_length = total_chars / sample_docs['documents'].__len__() if sample_docs['documents'] else 0
            
            # Count metadata fields
            metadata_fields = set()
            for metadata in sample_docs['metadatas']:
                metadata_fields.update(metadata.keys())
            
            return {
                'total_documents': count,
                'average_document_length': avg_doc_length,
                'metadata_fields': list(metadata_fields),
                'collection_name': self.collection_name,
                'embedding_model': self.embeddings.model
            }
        except Exception as e:
            return {
                'error': str(e),
                'total_documents': 0,
                'collection_name': self.collection_name
            }
