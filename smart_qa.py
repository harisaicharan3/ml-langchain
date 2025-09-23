#!/usr/bin/env python3
"""
Smart Document Q&A Assistant
Main Streamlit application for document question-answering using LangChain.
"""

import os
import sys
import tempfile
from pathlib import Path
from typing import Optional, Dict, Any

import streamlit as st
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Import our modules
from document_processor import DocumentProcessor
from vector_store import VectorStoreManager
from qa_chain import QuestionAnsweringChain, QAConfig
from chat_interface import ChatInterface

class SmartQAAssistant:
    """Main application class for the Smart Document Q&A Assistant."""
    
    def __init__(self):
        """Initialize the application."""
        self.chat_interface = ChatInterface()
        self.document_processor = None
        self.vector_store = None
        self.qa_chain = None
        
        # Initialize session state
        self.chat_interface.initialize_session_state()
    
    def check_openai_key(self) -> bool:
        """Check if OpenAI API key is available."""
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            st.error("❌ OpenAI API key not found!")
            st.markdown("""
            Please set your OpenAI API key in one of these ways:
            1. Create a `.env` file with: `OPENAI_API_KEY=your-key-here`
            2. Set environment variable: `export OPENAI_API_KEY=your-key-here`
            3. Use Streamlit secrets: Add to `.streamlit/secrets.toml`
            """)
            return False
        return True
    
    def process_document(self, uploaded_file, config: Dict[str, Any]) -> bool:
        """Process the uploaded document."""
        try:
            # Initialize document processor
            self.document_processor = DocumentProcessor(
                chunk_size=1000,
                chunk_overlap=200
            )
            
            # Process document
            with st.spinner("Processing document..."):
                # Read file bytes
                file_bytes = uploaded_file.read()
                
                # Process document
                result = self.document_processor.process_document_from_bytes(
                    file_bytes, 
                    uploaded_file.name
                )
                
                # Store document info
                st.session_state.document_info = result['metadata']
                
                # Initialize vector store
                self.vector_store = VectorStoreManager()
                
                # Add documents to vector store
                with st.spinner("Creating embeddings..."):
                    doc_ids = self.vector_store.add_documents(result['chunks'])
                
                # Store vector store in session state
                st.session_state.vector_store = self.vector_store
                
                # Initialize Q&A chain
                qa_config = QAConfig(
                    model_name=config['model_name'],
                    temperature=config['temperature'],
                    max_tokens=config['max_tokens'],
                    k_documents=config['k_documents'],
                    score_threshold=config['score_threshold'],
                    memory_enabled=config['memory_enabled'],
                    multi_query_enabled=config.get('multi_query_enabled', False),
                    num_search_queries=config.get('num_search_queries', 3)
                )
                
                self.qa_chain = QuestionAnsweringChain(
                    vector_store=self.vector_store,
                    config=qa_config
                )
                
                # Store Q&A chain in session state
                st.session_state.qa_chain = self.qa_chain
                st.session_state.document_processed = True
                
                return True
                
        except Exception as e:
            st.error(f"Error processing document: {str(e)}")
            return False
    
    def ask_question(self, question: str) -> Dict[str, Any]:
        """Ask a question and get an answer."""
        if not st.session_state.qa_chain:
            return {
                "answer": "No document processed yet. Please upload and process a document first.",
                "sources": [],
                "error": "No Q&A chain available"
            }
        
        try:
            # Validate question
            is_valid, error_msg = st.session_state.qa_chain.validate_question(question)
            if not is_valid:
                return {
                    "answer": f"Invalid question: {error_msg}",
                    "sources": [],
                    "error": error_msg
                }
            
            # Get answer
            result = st.session_state.qa_chain.ask_question_with_sources(question)
            
            return result
            
        except Exception as e:
            return {
                "answer": f"Error processing question: {str(e)}",
                "sources": [],
                "error": str(e)
            }
    
    def run(self):
        """Run the main application."""
        # Set page config
        st.set_page_config(
            page_title="Smart Document Q&A Assistant",
            page_icon="🤖",
            layout="wide",
            initial_sidebar_state="expanded"
        )
        
        # Check OpenAI API key
        if not self.check_openai_key():
            return
        
        # Main title
        st.title("🤖 Smart Document Q&A Assistant")
        st.markdown("Upload a document and ask questions about its content!")
        
        # Render sidebar
        config = self.chat_interface.render_sidebar()
        
        # Main content area
        if not st.session_state.document_processed:
            # Document upload section
            document_data = self.chat_interface.render_document_upload()
            
            if document_data:
                # Process document button
                if st.button("🔄 Process Document", type="primary"):
                    success = self.process_document(document_data['file'], config)
                    if success:
                        st.success("✅ Document processed successfully!")
                        st.rerun()
        else:
            # Document is processed, show chat interface
            col1, col2 = st.columns([2, 1])
            
            with col1:
                # Chat interface
                self.chat_interface.render_chat_interface()
            
            with col2:
                # Document info and analytics
                self.chat_interface.render_document_info(st.session_state.document_info)
                self.chat_interface.render_analytics(st.session_state.qa_chain)
                self.chat_interface.render_export_options()
        
        # Footer
        self.chat_interface.render_main_footer()
        self.chat_interface.render_sidebar_footer()

def main():
    """Main entry point."""
    app = SmartQAAssistant()
    app.run()

if __name__ == "__main__":
    main()
