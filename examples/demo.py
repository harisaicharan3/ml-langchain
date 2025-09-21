#!/usr/bin/env python3
"""
Demo script for the Smart Document Q&A Assistant.
Shows how to use the system programmatically.
"""

import os
import sys
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from document_processor import DocumentProcessor
from vector_store import VectorStoreManager
from qa_chain import QuestionAnsweringChain, QAConfig

def demo_basic_qa():
    """Demonstrate basic question-answering functionality."""
    print("🤖 Smart Document Q&A Assistant - Demo")
    print("="*50)
    
    # Check for OpenAI API key
    if not os.getenv("OPENAI_API_KEY"):
        print("❌ OpenAI API key not found!")
        print("Please set your OpenAI API key:")
        print("export OPENAI_API_KEY='your-api-key-here'")
        return
    
    # Sample document text
    sample_text = """
    Artificial Intelligence (AI) has revolutionized the healthcare industry by providing innovative solutions for diagnosis, treatment, and patient care. 
    This paper explores the various applications of AI in healthcare, including machine learning algorithms for medical imaging, 
    natural language processing for electronic health records, and predictive analytics for patient outcomes.
    
    Key findings from our research include:
    - AI-powered diagnostic tools have shown 95% accuracy in detecting certain cancers
    - Machine learning algorithms can reduce diagnostic time by 40%
    - Natural language processing improves patient record analysis by 60%
    - Predictive analytics help prevent 30% of preventable medical errors
    
    The research was conducted over 18 months, analyzing data from 50 hospitals across the United States. 
    We used a combination of quantitative analysis and qualitative interviews with healthcare professionals.
    """
    
    try:
        print("📄 Processing sample document...")
        
        # Create a temporary text file
        temp_file = Path("temp_document.txt")
        temp_file.write_text(sample_text)
        
        # Initialize document processor
        processor = DocumentProcessor(chunk_size=500, chunk_overlap=100)
        
        # Process document
        result = processor.process_document(str(temp_file))
        
        print(f"✅ Document processed: {result['metadata']['total_chunks']} chunks created")
        
        # Initialize vector store
        print("🔍 Creating vector embeddings...")
        vector_store = VectorStoreManager()
        
        # Add documents to vector store
        doc_ids = vector_store.add_documents(result['chunks'])
        print(f"✅ {len(doc_ids)} document chunks added to vector store")
        
        # Initialize Q&A chain
        print("🧠 Initializing Q&A system...")
        qa_config = QAConfig(
            model_name="gpt-3.5-turbo",
            temperature=0.1,
            max_tokens=500,
            k_documents=3
        )
        
        qa_chain = QuestionAnsweringChain(vector_store, qa_config)
        print("✅ Q&A system ready!")
        
        # Demo questions
        questions = [
            "What are the key findings about AI in healthcare?",
            "How accurate are AI diagnostic tools?",
            "What percentage of medical errors can be prevented?",
            "How long was the research conducted?",
            "What methods were used in the research?"
        ]
        
        print("\n💬 Asking questions about the document:")
        print("-" * 50)
        
        for i, question in enumerate(questions, 1):
            print(f"\n❓ Question {i}: {question}")
            
            # Get answer
            result = qa_chain.ask_question_with_sources(question)
            
            print(f"🤖 Answer: {result['answer']}")
            
            # Show sources
            if result.get('sources'):
                print("📚 Sources:")
                for j, source in enumerate(result['sources'][:2], 1):  # Show first 2 sources
                    print(f"   {j}. {source['content'][:100]}...")
            
            print("-" * 50)
        
        # Clean up
        temp_file.unlink()
        
        print("\n✅ Demo completed successfully!")
        
    except Exception as e:
        print(f"❌ Error during demo: {e}")
        print("Make sure you have installed the required dependencies:")
        print("pip install -r requirements.txt")

def demo_conversational_qa():
    """Demonstrate conversational Q&A with memory."""
    print("\n🗣️ Conversational Q&A Demo")
    print("="*30)
    
    if not os.getenv("OPENAI_API_KEY"):
        print("❌ OpenAI API key not found!")
        return
    
    # Sample document about a company
    company_text = """
    TechCorp Inc. is a leading technology company founded in 2010 by John Smith and Sarah Johnson. 
    The company specializes in artificial intelligence and cloud computing solutions for enterprise clients.
    
    In 2024, TechCorp reported revenue of $2.5 billion, representing 15% year-over-year growth. 
    The company has 5,000 employees across 20 offices worldwide, with headquarters in San Francisco.
    
    Key products include:
    - AI Analytics Platform: Used by 500+ companies for data analysis
    - Cloud Infrastructure Service: Powers 1 million+ applications
    - Enterprise Security Suite: Protects 10,000+ organizations
    
    The company went public in 2018 and is traded on the NASDAQ under the ticker symbol TECHC.
    """
    
    try:
        # Process document
        temp_file = Path("temp_company.txt")
        temp_file.write_text(company_text)
        
        processor = DocumentProcessor()
        result = processor.process_document(str(temp_file))
        
        # Create vector store and Q&A chain
        vector_store = VectorStoreManager()
        vector_store.add_documents(result['chunks'])
        
        qa_config = QAConfig(memory_enabled=True)
        qa_chain = QuestionAnsweringChain(vector_store, qa_config)
        
        # Conversational questions
        conversation = [
            "What is TechCorp?",
            "Who founded the company?",
            "What was their revenue in 2024?",
            "How many employees do they have?",
            "What are their main products?",
            "When did they go public?",
            "What's their stock ticker symbol?"
        ]
        
        print("Starting conversation...")
        print("-" * 40)
        
        for question in conversation:
            print(f"\n👤 User: {question}")
            
            result = qa_chain.ask_question(question)
            print(f"🤖 Assistant: {result['answer']}")
            
            # Show memory info
            memory_info = qa_chain.get_memory_summary()
            if memory_info.get('memory_enabled'):
                print(f"💭 Memory: {memory_info.get('conversation_turns', 0)} turns")
        
        print("\n✅ Conversational demo completed!")
        
        # Clean up
        temp_file.unlink()
        
    except Exception as e:
        print(f"❌ Error in conversational demo: {e}")

def demo_advanced_features():
    """Demonstrate advanced features."""
    print("\n🚀 Advanced Features Demo")
    print("="*30)
    
    if not os.getenv("OPENAI_API_KEY"):
        print("❌ OpenAI API key not found!")
        return
    
    # Sample technical document
    tech_text = """
    LangChain is a powerful framework for building applications with Large Language Models (LLMs).
    
    Key Components:
    1. Document Loaders: Support for PDF, Word, HTML, and text files
    2. Text Splitters: Recursive character splitting with configurable chunk sizes
    3. Vector Stores: ChromaDB and FAISS integration for embedding storage
    4. Retrieval QA Chains: Question-answering with source citations
    
    Installation: pip install langchain langchain-openai chromadb
    
    Basic Usage:
    ```python
    from langchain.document_loaders import PyPDFLoader
    from langchain.vectorstores import Chroma
    from langchain.chains import RetrievalQA
    
    loader = PyPDFLoader("document.pdf")
    documents = loader.load()
    vectorstore = Chroma.from_documents(documents, embeddings)
    qa_chain = RetrievalQA.from_chain_type(llm=llm, retriever=vectorstore.as_retriever())
    ```
    
    Best Practices:
    - Use chunk sizes of 500-1000 characters
    - Implement proper error handling
    - Monitor API usage and costs
    - Test with various document types
    """
    
    try:
        # Process document
        temp_file = Path("temp_tech.txt")
        temp_file.write_text(tech_text)
        
        processor = DocumentProcessor(chunk_size=300, chunk_overlap=50)
        result = processor.process_document(str(temp_file))
        
        # Create vector store
        vector_store = VectorStoreManager()
        vector_store.add_documents(result['chunks'])
        
        # Test different configurations
        configs = [
            QAConfig(model_name="gpt-3.5-turbo", temperature=0.1, k_documents=2),
            QAConfig(model_name="gpt-3.5-turbo", temperature=0.7, k_documents=4),
        ]
        
        question = "How do I install LangChain?"
        
        for i, config in enumerate(configs, 1):
            print(f"\n🔧 Configuration {i}:")
            print(f"   Model: {config.model_name}")
            print(f"   Temperature: {config.temperature}")
            print(f"   Documents: {config.k_documents}")
            
            qa_chain = QuestionAnsweringChain(vector_store, config)
            result = qa_chain.ask_question(question)
            
            print(f"🤖 Answer: {result['answer']}")
            
            # Get quality score
            quality_score = qa_chain.get_answer_quality_score(question, result['answer'])
            print(f"📊 Quality Score: {quality_score:.2f}")
        
        # Test similarity search
        print(f"\n🔍 Similarity Search Demo:")
        similar_docs = qa_chain.get_similar_documents("installation", k=3)
        for i, doc in enumerate(similar_docs, 1):
            print(f"   {i}. {doc.page_content[:100]}...")
        
        # Get vector store statistics
        stats = vector_store.get_statistics()
        print(f"\n📈 Vector Store Statistics:")
        print(f"   Total Documents: {stats.get('total_documents', 0)}")
        print(f"   Average Length: {stats.get('average_document_length', 0):.0f} chars")
        
        print("\n✅ Advanced features demo completed!")
        
        # Clean up
        temp_file.unlink()
        
    except Exception as e:
        print(f"❌ Error in advanced demo: {e}")

if __name__ == "__main__":
    print("🚀 Starting Smart Document Q&A Assistant Demo")
    print("=" * 60)
    
    # Run demos
    demo_basic_qa()
    demo_conversational_qa()
    demo_advanced_features()
    
    print("\n🎉 All demos completed!")
    print("\nTo run the full Streamlit app:")
    print("streamlit run smart_qa.py")