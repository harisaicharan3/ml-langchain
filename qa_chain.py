"""
Question-answering chain implementation using LangChain.
Handles the core Q&A logic with retrieval and generation.
"""

import os
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass

from langchain.chains import RetrievalQA
from langchain.chains.conversation.memory import ConversationBufferMemory
from langchain.chains.conversational_retrieval.base import ConversationalRetrievalChain
from langchain.llms import OpenAI
from langchain.chat_models import ChatOpenAI
from langchain.prompts import PromptTemplate
from langchain.schema import Document
from langchain.vectorstores.base import VectorStore
from langchain.retrievers.multi_query import MultiQueryRetriever

@dataclass
class QAConfig:
    """Configuration for the Q&A system."""
    model_name: str = "gpt-3.5-turbo"
    temperature: float = 0.1
    max_tokens: int = 1000
    k_documents: int = 4
    score_threshold: float = 0.7
    return_source_documents: bool = True
    memory_enabled: bool = True
    multi_query_enabled: bool = False
    num_search_queries: int = 3

class QuestionAnsweringChain:
    """Handles question-answering using LangChain with retrieval and generation."""
    
    def __init__(self, 
                 vector_store: VectorStore,
                 config: Optional[QAConfig] = None):
        """
        Initialize the Q&A chain.
        
        Args:
            vector_store: Vector store for document retrieval
            config: Configuration for the Q&A system
        """
        self.vector_store = vector_store
        self.config = config or QAConfig()
        
        # Initialize LLM
        self.llm = ChatOpenAI(
            model_name=self.config.model_name,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
            openai_api_key=os.getenv("OPENAI_API_KEY")
        )
        
        # Initialize memory for conversation
        self.memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True
        ) if self.config.memory_enabled else None
        
        # Initialize Q&A chain
        self.qa_chain = None
        self.conversational_chain = None
        self._initialize_chains()
    
    def _initialize_chains(self):
        """Initialize the Q&A chains."""
        # Create custom prompt template
        prompt_template = self._create_prompt_template()
        
        # Build base retriever
        base_retriever = self.vector_store.as_retriever(
            search_kwargs={
                "k": self.config.k_documents,
                "score_threshold": self.config.score_threshold
            }
        )

        # Optionally wrap with Multi-Query retriever for better recall
        retriever = base_retriever
        if getattr(self.config, "multi_query_enabled", False):
            try:
                retriever = MultiQueryRetriever.from_llm(
                    retriever=base_retriever,
                    llm=self.llm,
                    include_original=True,
                )
                # Hint to internal prompt to generate desired number of queries when supported
                if hasattr(retriever, "llm_chain") and hasattr(retriever.llm_chain, "prompt"):
                    # No strict contract to set k, but we can pass as a variable for prompts that support it
                    retriever.llm_chain.prompt.input_variables = list(set(retriever.llm_chain.prompt.input_variables + ["num_queries"]))
            except Exception:
                # Fallback to base retriever if multi-query setup fails
                retriever = base_retriever

        # Initialize retrieval QA chain
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=retriever,
            return_source_documents=self.config.return_source_documents,
            chain_type_kwargs={"prompt": prompt_template}
        )
        
        # Initialize conversational retrieval chain if memory is enabled
        if self.memory:
            self.conversational_chain = ConversationalRetrievalChain.from_llm(
                llm=self.llm,
                retriever=retriever,
                memory=self.memory,
                return_source_documents=self.config.return_source_documents,
                verbose=True
            )
    
    def _create_prompt_template(self) -> PromptTemplate:
        """Create a custom prompt template for the Q&A system."""
        template = """You are a helpful AI assistant that answers questions based on the provided documents. 
        Use the following pieces of context to answer the question at the end. If you don't know the answer based on the context, 
        just say that you don't know, don't try to make up an answer.

        Context:
        {context}

        Question: {question}

        Instructions:
        1. Answer the question based only on the provided context
        2. Be specific and cite relevant parts of the documents when possible
        3. If the context doesn't contain enough information, say so
        4. Use a clear and concise writing style
        5. If there are multiple relevant pieces of information, synthesize them coherently

        Answer:"""
        
        return PromptTemplate(
            template=template,
            input_variables=["context", "question"]
        )
    
    def ask_question(self, question: str, use_conversation: bool = True) -> Dict[str, Any]:
        """
        Ask a question and get an answer.
        
        Args:
            question: The question to ask
            use_conversation: Whether to use conversational memory
            
        Returns:
            Dictionary with answer and metadata
        """
        try:
            if use_conversation and self.conversational_chain:
                # Use conversational chain with memory
                result = self.conversational_chain({"question": question})
                
                return {
                    "answer": result["answer"],
                    "source_documents": result.get("source_documents", []),
                    "question": question,
                    "conversation_used": True
                }
            else:
                # Use simple retrieval QA chain
                result = self.qa_chain({"query": question})
                
                return {
                    "answer": result["result"],
                    "source_documents": result.get("source_documents", []),
                    "question": question,
                    "conversation_used": False
                }
        except Exception as e:
            return {
                "answer": f"Error processing question: {str(e)}",
                "source_documents": [],
                "question": question,
                "conversation_used": False,
                "error": str(e)
            }
    
    def ask_question_with_sources(self, question: str) -> Dict[str, Any]:
        """
        Ask a question and get an answer with detailed source information.
        
        Args:
            question: The question to ask
            
        Returns:
            Dictionary with answer, sources, and metadata
        """
        result = self.ask_question(question)
        
        # Process source documents
        sources = []
        for doc in result.get("source_documents", []):
            source_info = {
                "content": doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content,
                "metadata": doc.metadata,
                "relevance_score": getattr(doc, 'score', None)
            }
            sources.append(source_info)
        
        result["sources"] = sources
        return result
    
    def get_similar_documents(self, question: str, k: int = 5) -> List[Document]:
        """
        Get similar documents for a question without generating an answer.
        
        Args:
            question: The question to search for
            k: Number of documents to return
            
        Returns:
            List of similar documents
        """
        try:
            # Get similar documents
            similar_docs = self.vector_store.similarity_search(
                question, 
                k=k
            )
            return similar_docs
        except Exception as e:
            print(f"Error getting similar documents: {e}")
            return []
    
    def get_similar_documents_with_scores(self, question: str, k: int = 5) -> List[Tuple[Document, float]]:
        """
        Get similar documents with relevance scores.
        
        Args:
            question: The question to search for
            k: Number of documents to return
            
        Returns:
            List of tuples (document, score)
        """
        try:
            # Get similar documents with scores
            similar_docs = self.vector_store.similarity_search_with_score(
                question, 
                k=k
            )
            return similar_docs
        except Exception as e:
            print(f"Error getting similar documents with scores: {e}")
            return []
    
    def clear_memory(self):
        """Clear the conversation memory."""
        if self.memory:
            self.memory.clear()
    
    def get_memory_summary(self) -> Dict[str, Any]:
        """Get a summary of the conversation memory."""
        if not self.memory:
            return {"memory_enabled": False}
        
        try:
            memory_vars = self.memory.load_memory_variables({})
            chat_history = memory_vars.get("chat_history", [])
            
            return {
                "memory_enabled": True,
                "conversation_turns": len(chat_history),
                "recent_messages": [
                    {
                        "type": msg.__class__.__name__,
                        "content": msg.content
                    } for msg in chat_history[-5:]  # Last 5 messages
                ]
            }
        except Exception as e:
            return {
                "memory_enabled": True,
                "error": str(e)
            }
    
    def update_config(self, new_config: QAConfig):
        """Update the Q&A configuration."""
        self.config = new_config
        
        # Reinitialize with new config
        self.llm = ChatOpenAI(
            model_name=self.config.model_name,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
            openai_api_key=os.getenv("OPENAI_API_KEY")
        )
        
        self._initialize_chains()
    
    def get_config(self) -> Dict[str, Any]:
        """Get current configuration."""
        return {
            "model_name": self.config.model_name,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "k_documents": self.config.k_documents,
            "score_threshold": self.config.score_threshold,
            "return_source_documents": self.config.return_source_documents,
            "memory_enabled": self.config.memory_enabled,
            "multi_query_enabled": getattr(self.config, "multi_query_enabled", False),
            "num_search_queries": getattr(self.config, "num_search_queries", 3)
        }
    
    def validate_question(self, question: str) -> Tuple[bool, str]:
        """
        Validate a question before processing.
        
        Args:
            question: The question to validate
            
        Returns:
            Tuple of (is_valid, error_message)
        """
        if not question or not question.strip():
            return False, "Question cannot be empty"
        
        if len(question.strip()) < 3:
            return False, "Question is too short"
        
        if len(question) > 1000:
            return False, "Question is too long"
        
        return True, ""
    
    def get_answer_quality_score(self, question: str, answer: str) -> float:
        """
        Get a quality score for an answer (simple heuristic).
        
        Args:
            question: The original question
            answer: The generated answer
            
        Returns:
            Quality score between 0 and 1
        """
        if not answer or "don't know" in answer.lower() or "error" in answer.lower():
            return 0.0
        
        # Simple heuristics for answer quality
        score = 0.5  # Base score
        
        # Length check
        if len(answer) > 50:
            score += 0.2
        
        # Question word coverage
        question_words = set(question.lower().split())
        answer_words = set(answer.lower().split())
        word_overlap = len(question_words.intersection(answer_words)) / len(question_words)
        score += word_overlap * 0.3
        
        # Cap at 1.0
        return min(score, 1.0)
