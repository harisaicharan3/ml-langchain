# 🤖 Smart Document Q&A Assistant

A powerful document question-answering system built with LangChain that can understand and answer questions about any document!

## ✨ Features

- 📄 **Multi-Format Support**: PDF, Word, TXT, HTML, and more
- 🧠 **Smart Understanding**: Uses advanced AI to understand document content
- 💬 **Interactive Chat**: Natural conversation interface
- 🔍 **Semantic Search**: Find relevant information quickly
- 📊 **Source Citations**: See exactly where answers come from
- 🎨 **Beautiful UI**: Clean, modern interface with Streamlit
- ⚡ **Fast & Efficient**: Optimized for quick responses

## 🚀 Quick Start

1. **Install dependencies:**
```bash
pip install -r requirements.txt
```

2. **Set up your OpenAI API key:**
```bash
export OPENAI_API_KEY="your-api-key-here"
```
Or create a `.env` file with:
```
OPENAI_API_KEY=your-api-key-here
```

3. **Run the application:**
```bash
streamlit run smart_qa.py
```

4. **Upload a document and start asking questions!**

## 🎯 How It Works

1. **Document Processing**: Upload any document (PDF, Word, etc.)
2. **Text Extraction**: Automatically extract and clean text content
3. **Chunking**: Split documents into manageable pieces
4. **Embedding**: Convert text chunks into vector embeddings
5. **Storage**: Store embeddings in a vector database
6. **Querying**: Use semantic search to find relevant information
7. **Answering**: Generate accurate answers with source citations

## 📁 Project Structure

```
langgraph/
├── smart_qa.py              # Main Streamlit application
├── document_processor.py    # Document loading and processing
├── vector_store.py          # Vector database management
├── qa_chain.py             # Question-answering logic
├── chat_interface.py       # Chat UI components
├── examples/               # Sample documents
├── requirements.txt        # Dependencies
└── README.md              # This file
```

## 🔧 Configuration

The assistant uses several configurable parameters:

- **Chunk Size**: How large each text chunk should be (default: 1000)
- **Chunk Overlap**: Overlap between chunks (default: 200)
- **Model**: OpenAI model to use (default: gpt-3.5-turbo)
- **Temperature**: Response creativity (default: 0.1)

## 📚 Supported Document Types

- PDF files (.pdf)
- Word documents (.docx)
- Text files (.txt)
- HTML files (.html)
- Markdown files (.md)
- And more via LangChain's document loaders!

## 🎨 Example Usage

1. Upload a research paper about machine learning
2. Ask: "What are the main findings of this study?"
3. Get a detailed answer with specific page references
4. Follow up: "Can you explain the methodology used?"
5. Continue the conversation naturally!

## 🛠️ Advanced Features

- **Multi-document support**: Upload multiple documents and ask questions across all of them
- **Conversation memory**: The assistant remembers your previous questions
- **Source highlighting**: See exactly which parts of the document were used
- **Export conversations**: Save your Q&A sessions
- **Custom prompts**: Modify how the assistant responds

## 🔒 Privacy & Security

- All processing happens locally (except for OpenAI API calls)
- Documents are not stored permanently
- API keys are kept secure
- No data is shared with third parties

## 🤝 Contributing

Feel free to contribute to this project! Some ideas:
- Add support for more document types
- Implement different embedding models
- Add conversation export features
- Create custom UI themes
- Add batch processing capabilities

## 📄 License

MIT License - feel free to use this project for your own needs!

---

**Built with ❤️ using LangChain, Streamlit, and OpenAI**