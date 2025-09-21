#!/usr/bin/env python3
"""
End-to-End Validation Script for Smart Document Q&A Assistant
Tests all components and functionality.
"""

import os
import sys
import tempfile
import json
from pathlib import Path
from typing import Dict, Any, List

# Add current directory to path
sys.path.append(str(Path(__file__).parent))

def check_dependencies() -> bool:
    """Check if all required dependencies are installed."""
    print("🔍 Checking dependencies...")
    
    required_packages = [
        'streamlit',
        'langchain',
        'langchain_openai', 
        'chromadb',
        'sentence_transformers',
        'python-dotenv',
        'pypdf',
        'docx2txt',
        'beautifulsoup4',
        'tiktoken',
        'faiss-cpu'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package.replace('-', '_'))
            print(f"  ✅ {package}")
        except ImportError:
            print(f"  ❌ {package}")
            missing_packages.append(package)
    
    if missing_packages:
        print(f"\n❌ Missing packages: {', '.join(missing_packages)}")
        print("Run: pip install -r requirements.txt")
        return False
    
    print("✅ All dependencies found!")
    return True

def check_openai_key() -> bool:
    """Check if OpenAI API key is available."""
    print("\n🔑 Checking OpenAI API key...")
    
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("❌ OpenAI API key not found!")
        print("Set it with: export OPENAI_API_KEY='your-key-here'")
        return False
    
    if len(api_key) < 20:
        print("❌ OpenAI API key seems too short!")
        return False
    
    print("✅ OpenAI API key found!")
    return True

def test_document_processor() -> bool:
    """Test document processing functionality."""
    print("\n📄 Testing document processor...")
    
    try:
        from document_processor import DocumentProcessor
        
        # Create sample text
        sample_text = """
        Artificial Intelligence (AI) has revolutionized healthcare.
        Key findings include 95% accuracy in cancer detection.
        The research was conducted over 18 months.
        """
        
        # Create temporary file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            f.write(sample_text)
            temp_file = f.name
        
        # Test processor
        processor = DocumentProcessor(chunk_size=100, chunk_overlap=20)
        result = processor.process_document(temp_file)
        
        # Validate results
        assert result['metadata']['total_chunks'] > 0, "No chunks created"
        assert len(result['chunks']) > 0, "No chunks in result"
        assert result['metadata']['total_characters'] > 0, "No characters processed"
        
        print(f"  ✅ Processed {result['metadata']['total_chunks']} chunks")
        print(f"  ✅ Total characters: {result['metadata']['total_characters']}")
        
        # Clean up
        os.unlink(temp_file)
        
        return True
        
    except Exception as e:
        print(f"  ❌ Document processor test failed: {e}")
        return False

def test_vector_store() -> bool:
    """Test vector store functionality."""
    print("\n🗄️ Testing vector store...")
    
    try:
        from vector_store import VectorStoreManager
        from document_processor import DocumentProcessor
        from langchain.schema import Document
        
        # Create sample documents
        docs = [
            Document(page_content="AI is transforming healthcare", metadata={"source": "test1"}),
            Document(page_content="Machine learning improves diagnosis", metadata={"source": "test2"}),
            Document(page_content="Deep learning enables drug discovery", metadata={"source": "test3"})
        ]
        
        # Test vector store
        vector_store = VectorStoreManager()
        
        # Add documents
        doc_ids = vector_store.add_documents(docs)
        assert len(doc_ids) == 3, "Failed to add documents"
        
        # Test search
        results = vector_store.similarity_search("healthcare AI", k=2)
        assert len(results) > 0, "No search results"
        
        # Test collection info
        info = vector_store.get_collection_info()
        assert info['document_count'] == 3, "Wrong document count"
        
        print(f"  ✅ Added {len(doc_ids)} documents")
        print(f"  ✅ Search returned {len(results)} results")
        print(f"  ✅ Collection has {info['document_count']} documents")
        
        return True
        
    except Exception as e:
        print(f"  ❌ Vector store test failed: {e}")
        return False

def test_qa_chain() -> bool:
    """Test Q&A chain functionality."""
    print("\n🤖 Testing Q&A chain...")
    
    try:
        from qa_chain import QuestionAnsweringChain, QAConfig
        from vector_store import VectorStoreManager
        from langchain.schema import Document
        
        # Create sample documents
        docs = [
            Document(page_content="Artificial Intelligence (AI) has revolutionized healthcare by providing innovative solutions for diagnosis and treatment.", metadata={"source": "healthcare_ai"}),
            Document(page_content="Machine learning algorithms can reduce diagnostic time by 40% and improve accuracy to 95%.", metadata={"source": "ml_benefits"}),
            Document(page_content="The research was conducted over 18 months analyzing data from 50 hospitals.", metadata={"source": "research_method"})
        ]
        
        # Create vector store
        vector_store = VectorStoreManager()
        vector_store.add_documents(docs)
        
        # Create Q&A chain
        config = QAConfig(
            model_name="gpt-3.5-turbo",
            temperature=0.1,
            max_tokens=200,
            k_documents=2
        )
        
        qa_chain = QuestionAnsweringChain(vector_store, config)
        
        # Test questions
        test_questions = [
            "What is AI's impact on healthcare?",
            "How much can diagnostic time be reduced?",
            "How long was the research conducted?"
        ]
        
        for question in test_questions:
            result = qa_chain.ask_question(question)
            assert 'answer' in result, "No answer in result"
            assert len(result['answer']) > 10, "Answer too short"
            print(f"  ✅ Q: {question}")
            print(f"     A: {result['answer'][:100]}...")
        
        # Test validation
        is_valid, error = qa_chain.validate_question("What is AI?")
        assert is_valid, f"Question validation failed: {error}"
        
        print("  ✅ Q&A chain working correctly")
        return True
        
    except Exception as e:
        print(f"  ❌ Q&A chain test failed: {e}")
        return False

def test_chat_interface() -> bool:
    """Test chat interface components."""
    print("\n💬 Testing chat interface...")
    
    try:
        from chat_interface import ChatInterface
        
        # Test interface initialization
        interface = ChatInterface()
        interface.initialize_session_state()
        
        # Test configuration rendering
        config = interface.render_sidebar()
        assert 'model_name' in config, "Missing model_name in config"
        assert 'temperature' in config, "Missing temperature in config"
        
        print("  ✅ Chat interface initialized")
        print("  ✅ Configuration rendering works")
        
        return True
        
    except Exception as e:
        print(f"  ❌ Chat interface test failed: {e}")
        return False

def test_end_to_end_workflow() -> bool:
    """Test complete end-to-end workflow."""
    print("\n🔄 Testing end-to-end workflow...")
    
    try:
        from document_processor import DocumentProcessor
        from vector_store import VectorStoreManager
        from qa_chain import QuestionAnsweringChain, QAConfig
        
        # Sample document
        sample_doc = """
        TechCorp Inc. is a leading technology company founded in 2010.
        The company specializes in AI and cloud computing solutions.
        In 2024, TechCorp reported revenue of $2.5 billion.
        The company has 5,000 employees across 20 offices worldwide.
        Key products include AI Analytics Platform and Cloud Infrastructure Service.
        """
        
        # Create temporary file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            f.write(sample_doc)
            temp_file = f.name
        
        # Step 1: Process document
        processor = DocumentProcessor(chunk_size=200, chunk_overlap=50)
        result = processor.process_document(temp_file)
        
        # Step 2: Create vector store
        vector_store = VectorStoreManager()
        vector_store.add_documents(result['chunks'])
        
        # Step 3: Create Q&A chain
        config = QAConfig(temperature=0.1, k_documents=2)
        qa_chain = QuestionAnsweringChain(vector_store, config)
        
        # Step 4: Ask questions
        questions = [
            "What is TechCorp?",
            "When was it founded?",
            "What was their revenue in 2024?",
            "How many employees do they have?"
        ]
        
        answers = []
        for question in questions:
            result = qa_chain.ask_question(question)
            answers.append(result['answer'])
            print(f"  Q: {question}")
            print(f"  A: {result['answer'][:100]}...")
        
        # Validate answers contain relevant information
        assert any("2010" in answer for answer in answers), "Founding year not found"
        assert any("2.5 billion" in answer for answer in answers), "Revenue not found"
        assert any("5,000" in answer for answer in answers), "Employee count not found"
        
        print("  ✅ End-to-end workflow successful")
        
        # Clean up
        os.unlink(temp_file)
        
        return True
        
    except Exception as e:
        print(f"  ❌ End-to-end workflow test failed: {e}")
        return False

def run_performance_test() -> bool:
    """Run basic performance tests."""
    print("\n⚡ Running performance tests...")
    
    try:
        import time
        from document_processor import DocumentProcessor
        from vector_store import VectorStoreManager
        from qa_chain import QuestionAnsweringChain, QAConfig
        
        # Create larger sample document
        large_doc = "Artificial Intelligence is transforming healthcare. " * 100
        large_doc += "Machine learning algorithms improve diagnosis accuracy. " * 100
        large_doc += "Deep learning enables drug discovery. " * 100
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            f.write(large_doc)
            temp_file = f.name
        
        # Time document processing
        start_time = time.time()
        processor = DocumentProcessor(chunk_size=500, chunk_overlap=100)
        result = processor.process_document(temp_file)
        process_time = time.time() - start_time
        
        # Time vector store creation
        start_time = time.time()
        vector_store = VectorStoreManager()
        vector_store.add_documents(result['chunks'])
        vector_time = time.time() - start_time
        
        # Time Q&A
        config = QAConfig(temperature=0.1, k_documents=3)
        qa_chain = QuestionAnsweringChain(vector_store, config)
        
        start_time = time.time()
        result = qa_chain.ask_question("What is AI's impact on healthcare?")
        qa_time = time.time() - start_time
        
        print(f"  📊 Document processing: {process_time:.2f}s")
        print(f"  📊 Vector store creation: {vector_time:.2f}s")
        print(f"  📊 Q&A response: {qa_time:.2f}s")
        print(f"  📊 Total time: {process_time + vector_time + qa_time:.2f}s")
        
        # Clean up
        os.unlink(temp_file)
        
        return True
        
    except Exception as e:
        print(f"  ❌ Performance test failed: {e}")
        return False

def main():
    """Run all validation tests."""
    print("🧪 Smart Document Q&A Assistant - E2E Validation")
    print("=" * 60)
    
    tests = [
        ("Dependencies", check_dependencies),
        ("OpenAI API Key", check_openai_key),
        ("Document Processor", test_document_processor),
        ("Vector Store", test_vector_store),
        ("Q&A Chain", test_qa_chain),
        ("Chat Interface", test_chat_interface),
        ("End-to-End Workflow", test_end_to_end_workflow),
        ("Performance", run_performance_test)
    ]
    
    results = {}
    
    for test_name, test_func in tests:
        try:
            results[test_name] = test_func()
        except Exception as e:
            print(f"  ❌ {test_name} test crashed: {e}")
            results[test_name] = False
    
    # Summary
    print("\n" + "=" * 60)
    print("📋 VALIDATION SUMMARY")
    print("=" * 60)
    
    passed = sum(results.values())
    total = len(results)
    
    for test_name, passed in results.items():
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"{status} {test_name}")
    
    print(f"\nOverall: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 All tests passed! The system is ready to use.")
        print("\nTo run the application:")
        print("1. Set your OpenAI API key: export OPENAI_API_KEY='your-key'")
        print("2. Run: streamlit run smart_qa.py")
    else:
        print(f"\n⚠️  {total - passed} tests failed. Please fix the issues above.")
    
    return passed == total

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
