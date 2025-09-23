"""
Chat interface components for the Streamlit application.
Provides UI components for document upload, chat, and display.
"""

import streamlit as st
import pandas as pd
from typing import List, Dict, Any, Optional
from datetime import datetime
import json

class ChatInterface:
    """Handles the chat interface components for Streamlit."""
    
    def __init__(self):
        """Initialize the chat interface."""
        self.session_state = st.session_state
    
    def initialize_session_state(self):
        """Initialize session state variables."""
        if 'messages' not in self.session_state:
            self.session_state.messages = []
        
        if 'document_processed' not in self.session_state:
            self.session_state.document_processed = False
        
        if 'qa_chain' not in self.session_state:
            self.session_state.qa_chain = None
        
        if 'vector_store' not in self.session_state:
            self.session_state.vector_store = None
        
        if 'document_info' not in self.session_state:
            self.session_state.document_info = None
    
    def render_sidebar(self) -> Dict[str, Any]:
        """Render the sidebar with configuration options."""
        st.sidebar.title("⚙️ Configuration")
        
        # Model configuration
        st.sidebar.subheader("🤖 AI Model")
        model_name = st.sidebar.selectbox(
            "Model",
            ["gpt-3.5-turbo", "gpt-4", "gpt-4-turbo-preview"],
            index=0
        )
        
        temperature = st.sidebar.slider(
            "Temperature (Creativity)",
            min_value=0.0,
            max_value=1.0,
            value=0.1,
            step=0.1,
            help="Lower values make responses more focused, higher values more creative"
        )
        
        max_tokens = st.sidebar.slider(
            "Max Tokens",
            min_value=100,
            max_value=2000,
            value=1000,
            step=100,
            help="Maximum length of AI responses"
        )
        
        # Retrieval configuration
        st.sidebar.subheader("🔍 Retrieval Settings")
        k_documents = st.sidebar.slider(
            "Number of Documents",
            min_value=1,
            max_value=10,
            value=4,
            help="Number of document chunks to retrieve for context"
        )
        
        score_threshold = st.sidebar.slider(
            "Relevance Threshold",
            min_value=0.0,
            max_value=1.0,
            value=0.7,
            step=0.1,
            help="Minimum similarity score for document relevance"
        )
        
        # Memory settings
        st.sidebar.subheader("💭 Memory")
        memory_enabled = st.sidebar.checkbox(
            "Enable Conversation Memory",
            value=True,
            help="Remember previous questions in the conversation"
        )
        
        # Retrieval enhancement
        st.sidebar.subheader("🧠 Retrieval Enhancements")
        multi_query_enabled = st.sidebar.checkbox(
            "Enable Multi-Query Retrieval",
            value=False,
            help="Improve recall by generating multiple reformulated queries"
        )
        num_search_queries = st.sidebar.slider(
            "Number of Reformulated Queries",
            min_value=2,
            max_value=8,
            value=3,
            help="How many alternative queries to generate"
        )
        
        return {
            "model_name": model_name,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "k_documents": k_documents,
            "score_threshold": score_threshold,
            "memory_enabled": memory_enabled,
            "multi_query_enabled": multi_query_enabled,
            "num_search_queries": num_search_queries
        }
    
    def render_document_upload(self) -> Optional[Dict[str, Any]]:
        """Render the document upload section."""
        st.header("📄 Upload Document")
        
        # File upload
        uploaded_file = st.file_uploader(
            "Choose a document",
            type=['pdf', 'docx', 'txt', 'html', 'md'],
            help="Supported formats: PDF, Word, Text, HTML, Markdown"
        )
        
        if uploaded_file is not None:
            # Display file info
            st.success(f"✅ File uploaded: {uploaded_file.name}")
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("File Size", f"{uploaded_file.size / 1024:.1f} KB")
            with col2:
                st.metric("File Type", uploaded_file.type)
            with col3:
                st.metric("Status", "Ready to Process")
            
            return {
                "file": uploaded_file,
                "filename": uploaded_file.name,
                "file_type": uploaded_file.type,
                "file_size": uploaded_file.size
            }
        
        return None
    
    def render_document_processing(self, document_data: Dict[str, Any]):
        """Render the document processing section."""
        st.subheader("🔄 Processing Document")
        
        with st.spinner("Processing document..."):
            # This would be called from the main app
            # For now, we'll show a placeholder
            st.info("Document processing will be handled by the main application")
    
    def render_chat_interface(self):
        """Render the main chat interface."""
        st.header("💬 Chat with Your Document")
        
        # Display chat messages
        for message in self.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                
                # Show sources if available
                if message.get("sources"):
                    with st.expander("📚 Sources"):
                        for i, source in enumerate(message["sources"]):
                            st.write(f"**Source {i+1}:**")
                            st.write(f"Content: {source['content']}")
                            if source.get('metadata'):
                                st.write(f"Metadata: {source['metadata']}")
        
        # Chat input
        if prompt := st.chat_input("Ask a question about your document..."):
            # Add user message
            self.session_state.messages.append({
                "role": "user",
                "content": prompt,
                "timestamp": datetime.now()
            })
            
            # Display user message
            with st.chat_message("user"):
                st.markdown(prompt)
            
            # Generate response (placeholder)
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    # This would be called from the main app
                    response = "This is a placeholder response. The actual Q&A will be implemented in the main app."
                    st.markdown(response)
            
            # Add assistant message
            self.session_state.messages.append({
                "role": "assistant",
                "content": response,
                "timestamp": datetime.now()
            })
    
    def render_document_info(self, document_info: Dict[str, Any]):
        """Render document information panel."""
        st.subheader("📊 Document Information")
        
        if document_info:
            col1, col2 = st.columns(2)
            
            with col1:
                st.metric("Total Chunks", document_info.get('total_chunks', 0))
                st.metric("Total Characters", document_info.get('total_characters', 0))
            
            with col2:
                st.metric("Average Chunk Size", f"{document_info.get('average_chunk_size', 0):.0f}")
                st.metric("File Name", document_info.get('file_name', 'Unknown'))
            
            # Document preview
            if 'preview' in document_info:
                with st.expander("📖 Document Preview"):
                    st.text(document_info['preview'])
        else:
            st.info("No document information available")
    
    def render_analytics(self, qa_chain):
        """Render analytics and statistics."""
        st.subheader("📈 Analytics")
        
        if qa_chain:
            # Memory information
            memory_info = qa_chain.get_memory_summary()
            if memory_info.get('memory_enabled'):
                st.metric("Conversation Turns", memory_info.get('conversation_turns', 0))
            
            # Configuration
            config = qa_chain.get_config()
            with st.expander("⚙️ Current Configuration"):
                config_df = pd.DataFrame(list(config.items()), columns=['Setting', 'Value'])
                st.dataframe(config_df, use_container_width=True)
        else:
            st.info("No analytics available - process a document first")
    
    def render_export_options(self):
        """Render export options for conversations."""
        st.subheader("💾 Export Options")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("📄 Export Conversation"):
                self.export_conversation()
        
        with col2:
            if st.button("🗑️ Clear Conversation"):
                self.clear_conversation()
    
    def export_conversation(self):
        """Export the current conversation."""
        if not self.session_state.messages:
            st.warning("No conversation to export")
            return
        
        # Prepare conversation data
        conversation_data = {
            "timestamp": datetime.now().isoformat(),
            "messages": self.session_state.messages,
            "document_info": self.session_state.document_info
        }
        
        # Convert to JSON
        conversation_json = json.dumps(conversation_data, indent=2, default=str)
        
        # Create download button
        st.download_button(
            label="Download Conversation",
            data=conversation_json,
            file_name=f"conversation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
            mime="application/json"
        )
    
    def clear_conversation(self):
        """Clear the current conversation."""
        self.session_state.messages = []
        if self.session_state.qa_chain:
            self.session_state.qa_chain.clear_memory()
        st.success("Conversation cleared!")
        st.rerun()
    
    def render_error_message(self, error: str):
        """Render an error message."""
        st.error(f"❌ Error: {error}")
    
    def render_success_message(self, message: str):
        """Render a success message."""
        st.success(f"✅ {message}")
    
    def render_warning_message(self, message: str):
        """Render a warning message."""
        st.warning(f"⚠️ {message}")
    
    def render_info_message(self, message: str):
        """Render an info message."""
        st.info(f"ℹ️ {message}")
    
    def render_loading_spinner(self, message: str = "Processing..."):
        """Render a loading spinner."""
        return st.spinner(message)
    
    def render_progress_bar(self, value: float, message: str = "Progress"):
        """Render a progress bar."""
        return st.progress(value, text=message)
    
    def render_sidebar_footer(self):
        """Render the sidebar footer."""
        st.sidebar.markdown("---")
        st.sidebar.markdown("**Smart Document Q&A Assistant**")
        st.sidebar.markdown("Built with ❤️ using LangChain")
        st.sidebar.markdown("Version 1.0.0")
    
    def render_main_footer(self):
        """Render the main footer."""
        st.markdown("---")
        st.markdown(
            """
            <div style='text-align: center; color: #666;'>
                <p>🤖 Smart Document Q&A Assistant | Built with LangChain & Streamlit</p>
                <p>Upload a document and start asking questions!</p>
            </div>
            """,
            unsafe_allow_html=True
        )
