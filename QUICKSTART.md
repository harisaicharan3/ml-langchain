# 🚀 Quick Start Guide

## Prerequisites

1. **Python 3.8+** installed
2. **OpenAI API Key** (get one from [OpenAI](https://platform.openai.com/api-keys))

## Installation & Setup

### Option 1: Automated Setup (Recommended)
```bash
cd /Users/harisaicharanchalla/Documents/langgraph
./setup.sh
```

### Option 2: Manual Setup
```bash
# 1. Install dependencies
pip3 install -r requirements.txt

# 2. Set OpenAI API key
export OPENAI_API_KEY="your-api-key-here"

# 3. Run validation
python3 validate_e2e.py
```

## Running the Application

### 1. Start the Streamlit App
```bash
streamlit run smart_qa.py
```

The app will open in your browser at `http://localhost:8501`

### 2. Upload a Document
- Click "Choose a document" 
- Select a PDF, Word, TXT, HTML, or Markdown file
- Click "Process Document"

### 3. Ask Questions
- Type your question in the chat input
- Get AI-powered answers with source citations
- Continue the conversation naturally

## Testing & Validation

### Run E2E Validation
```bash
python3 validate_e2e.py
```

This will test:
- ✅ Dependencies installation
- ✅ OpenAI API connectivity
- ✅ Document processing
- ✅ Vector store functionality
- ✅ Q&A chain
- ✅ Chat interface
- ✅ End-to-end workflow
- ✅ Performance benchmarks

### Run Demo Script
```bash
python3 examples/demo.py
```

## Example Usage

### Sample Questions to Try:
- "What are the main findings?"
- "Summarize the key points"
- "What methodology was used?"
- "Who are the authors?"
- "What are the conclusions?"

### Supported Document Types:
- 📄 PDF files (.pdf)
- 📝 Word documents (.docx)
- 📄 Text files (.txt)
- 🌐 HTML files (.html)
- 📝 Markdown files (.md)

## Troubleshooting

### Common Issues:

1. **"OpenAI API key not found"**
   ```bash
   export OPENAI_API_KEY="your-key-here"
   ```

2. **"pip command not found"**
   ```bash
   python3 -m pip install -r requirements.txt
   ```

3. **"xcode-select: note: No developer tools found"**
   ```bash
   xcode-select --install
   ```

4. **"ModuleNotFoundError"**
   ```bash
   pip3 install --user -r requirements.txt
   ```

### Performance Tips:

- Use smaller chunk sizes (500-1000) for faster processing
- Reduce k_documents (2-4) for quicker responses
- Use GPT-3.5-turbo for faster, cheaper responses
- Enable conversation memory for better context

## Configuration

### Model Settings:
- **Model**: GPT-3.5-turbo, GPT-4, GPT-4-turbo
- **Temperature**: 0.1 (focused) to 1.0 (creative)
- **Max Tokens**: 100-2000 characters
- **Documents**: 1-10 chunks for context

### Retrieval Settings:
- **Chunk Size**: 500-2000 characters
- **Chunk Overlap**: 100-500 characters
- **Relevance Threshold**: 0.5-0.9

## Next Steps

1. **Try different documents** - Upload your own files
2. **Experiment with settings** - Adjust model parameters
3. **Explore features** - Use conversation memory, export chats
4. **Check analytics** - View document statistics and usage

## Support

If you encounter issues:
1. Run `python3 validate_e2e.py` to diagnose problems
2. Check the console output for error messages
3. Verify your OpenAI API key is valid
4. Ensure all dependencies are installed

---

**Happy questioning! 🤖📚**
