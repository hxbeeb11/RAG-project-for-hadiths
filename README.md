# HadithGPT - RAG System for Sahih Bukhari

A Retrieval-Augmented Generation (RAG) system that enables natural language queries against the complete Sahih Bukhari hadith collection using vector search and AI-powered responses.

## 🎯 Project Overview

This project implements a production-ready RAG pipeline that:
- **Parses** the Sahih Bukhari PDF into structured hadith records
- **Embeds** hadiths using BGE-small-en model for semantic search
- **Stores** vectors in Chroma Cloud for scalable retrieval
- **Answers** questions using Azure OpenAI with authentic hadith context

## 🏗️ Architecture

```
PDF → Parser → JSONL → Embeddings → Chroma Cloud → Query → RAG Response
```

### Components

1. **`ingest.py`** - PDF parser that extracts hadiths by headers/separators
2. **`upload_chroma.py`** - Streams JSONL, chunks oversized texts, embeds, and uploads to Chroma Cloud
3. **`test_retrieval.py`** - Simple retrieval test to verify vector search
4. **`rag_pipeline.py`** - Complete RAG system (embed → retrieve → generate)

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- Chroma Cloud account
- Azure OpenAI account

### Installation

```bash
# Clone the repository
git clone <your-repo-url>
cd HadithGPT

# Install dependencies
pip install -r requirements.txt
```

### Configuration

Create a `.env` file with your credentials:

```env
# Chroma Cloud
CHROMA_API_KEY=your_chroma_api_key
CHROMA_TENANT=your_tenant_id
CHROMA_DATABASE=HadithGPT
CHROMA_COLLECTION=hadiths

# Azure OpenAI
AZURE_OPENAI_API_KEY=your_azure_openai_key
AZURE_OPENAI_API_VERSION=2024-04-01-preview
AZURE_OPENAI_ENDPOINT=https://your-endpoint.openai.azure.com/
AZURE_OPENAI_DEPLOYMENT=your_deployment_name
AZURE_OPENAI_MODEL=gpt-4

# Optional: Customize retrieval
TOP_K=5
EMBEDDING_MODEL=BAAI/bge-small-en
```

### Usage

1. **Parse PDF** (one-time setup):
```bash
python ingest.py
```

2. **Upload to Chroma Cloud** (one-time setup):
```bash
python upload_chroma.py
```

3. **Run RAG queries**:
```bash
# Default query
python rag_pipeline.py

# Custom query
TEST_QUERY="What are the virtues of prayer?" python rag_pipeline.py
```

## 📁 Project Structure

```
HadithGPT/
├── data/
│   ├── hadiths.jsonl          # Parsed hadith records
│   ├── ingest_state.json     # Ingestion progress
│   └── upload_state.json     # Upload progress
├── ingest.py                 # PDF parser
├── upload_chroma.py          # Vector uploader
├── test_retrieval.py         # Retrieval test
├── rag_pipeline.py           # Main RAG system
├── requirements.txt           # Dependencies
├── .env                      # Configuration
└── README.md                 # This file
```

## 🔧 Customization for Your Documents

This project can be adapted for any document type. Here's how to modify it:

### 1. Modify `ingest.py` for Different Document Types

**For Excel/CSV files:**
```python
import pandas as pd

def load_excel_data(file_path):
    df = pd.read_excel(file_path)
    records = []
    for _, row in df.iterrows():
        records.append({
            "page_content": row['content'],
            "metadata": {
                "id": row['id'],
                "category": row['category'],
                "source": "excel"
            }
        })
    return records
```

**For multiple PDFs:**
```python
def process_multiple_pdfs(pdf_directory):
    for pdf_file in Path(pdf_directory).glob("*.pdf"):
        # Process each PDF
        # Combine results
```

**For web scraping:**
```python
import requests
from bs4 import BeautifulSoup

def scrape_website(url):
    response = requests.get(url)
    soup = BeautifulSoup(response.content, 'html.parser')
    # Extract content and metadata
```

### 2. Adjust `upload_chroma.py` for Your Data

**Modify chunking strategy:**
```python
# For shorter documents
MAX_DOC_BYTES = 8000
TARGET_CHUNK_BYTES = 1000

# For longer documents
MAX_DOC_BYTES = 32000
TARGET_CHUNK_BYTES = 2000
```

**Custom metadata extraction:**
```python
def extract_custom_metadata(record):
    return {
        "document_id": record.get("id"),
        "category": record.get("category"),
        "date": record.get("date"),
        "author": record.get("author")
    }
```

### 3. Adapt `rag_pipeline.py` for Your Domain

**Customize system prompt:**
```python
system_prompt = """You are an expert assistant for [YOUR DOMAIN].
Your role is to provide accurate, helpful answers based on the provided context.

Guidelines:
- Base your answers strictly on the provided context
- If the context doesn't contain relevant information, say so clearly
- Provide specific references when citing
- Be professional and helpful in your tone"""
```

## 🔄 Using Alternative LLM APIs

The system is designed to be flexible with different LLM providers. Here's how to adapt it:

### OpenAI API (Direct)
```python
import openai

def generate_response_openai(query: str, context: str) -> str:
    openai.api_key = os.environ.get("OPENAI_API_KEY")
    
    response = openai.ChatCompletion.create(
        model="gpt-3.5-turbo",  # or gpt-4
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Question: {query}\n\nContext: {context}"}
        ],
        temperature=0.3,
        max_tokens=1000
    )
    return response.choices[0].message.content
```

### Anthropic Claude API
```python
import anthropic

def generate_response_claude(query: str, context: str) -> str:
    client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
    
    response = client.messages.create(
        model="claude-3-sonnet-20240229",
        max_tokens=1000,
        messages=[{
            "role": "user",
            "content": f"{system_prompt}\n\nQuestion: {query}\n\nContext: {context}"
        }]
    )
    return response.content[0].text
```

### Google Gemini API
```python
import google.generativeai as genai

def generate_response_gemini(query: str, context: str) -> str:
    genai.configure(api_key=os.environ.get("GOOGLE_API_KEY"))
    model = genai.GenerativeModel('gemini-pro')
    
    prompt = f"{system_prompt}\n\nQuestion: {query}\n\nContext: {context}"
    response = model.generate_content(prompt)
    return response.text
```

### Local LLM (Ollama)
```python
import requests

def generate_response_ollama(query: str, context: str) -> str:
    url = "http://localhost:11434/api/generate"
    data = {
        "model": "llama2",  # or any Ollama model
        "prompt": f"{system_prompt}\n\nQuestion: {query}\n\nContext: {context}",
        "stream": False
    }
    
    response = requests.post(url, json=data)
    return response.json()["response"]
```

### Hugging Face Transformers
```python
from transformers import pipeline

def generate_response_hf(query: str, context: str) -> str:
    generator = pipeline("text-generation", model="microsoft/DialoGPT-medium")
    
    prompt = f"{system_prompt}\n\nQuestion: {query}\n\nContext: {context}"
    response = generator(prompt, max_length=1000, temperature=0.3)
    return response[0]["generated_text"]
```

### Environment Variables for Different Providers

**OpenAI:**
```env
OPENAI_API_KEY=your_openai_key
OPENAI_MODEL=gpt-3.5-turbo
```

**Anthropic:**
```env
ANTHROPIC_API_KEY=your_anthropic_key
ANTHROPIC_MODEL=claude-3-sonnet-20240229
```

**Google:**
```env
GOOGLE_API_KEY=your_google_key
GOOGLE_MODEL=gemini-pro
```

**Ollama (Local):**
```env
OLLAMA_URL=http://localhost:11434
OLLAMA_MODEL=llama2
```

## 🛠️ Advanced Configuration

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `TOP_K` | Number of retrieved documents | 5 |
| `EMBEDDING_MODEL` | Embedding model name | BAAI/bge-small-en |
| `EMBED_BATCH` | Batch size for embeddings | 128 |
| `CHROMA_MAX_DOC_BYTES` | Max document size in bytes | 15000 |
| `CHROMA_TARGET_CHUNK_BYTES` | Target chunk size | 1200 |

### Performance Tuning

**For large datasets:**
- Increase `EMBED_BATCH` for faster embedding
- Use smaller `CHROMA_TARGET_CHUNK_BYTES` for better precision
- Implement parallel processing for uploads

**For better retrieval:**
- Experiment with different embedding models
- Adjust `TOP_K` based on your use case
- Fine-tune chunking strategy

## 📊 Example Queries

```bash
# Islamic questions
TEST_QUERY="What are the conditions for prayer?" python rag_pipeline.py
TEST_QUERY="Tell me about fasting in Ramadan" python rag_pipeline.py

# General knowledge (if adapted)
TEST_QUERY="What are the benefits of exercise?" python rag_pipeline.py
TEST_QUERY="Explain machine learning concepts" python rag_pipeline.py
```

## 🔍 Troubleshooting

### Common Issues

1. **Chroma Cloud connection errors:**
   - Verify API key and tenant ID
   - Check database exists in Chroma Cloud dashboard

2. **Azure OpenAI errors:**
   - Confirm endpoint and deployment name
   - Check API key permissions

3. **Memory issues with large PDFs:**
   - Use streaming approach in `ingest.py`
   - Process in smaller batches

4. **Poor retrieval quality:**
   - Adjust chunking strategy
   - Try different embedding models
   - Fine-tune `TOP_K` parameter

### Debug Mode

Enable verbose logging:
```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

## 📄 License

This project is open source.

## 🙏 Acknowledgments

- **Sahih Bukhari** - The authentic hadith collection
- **BGE-small-en** - Embedding model by BAAI
- **Chroma Cloud** - Vector database service
- **Azure OpenAI** - Language model service

**Happy RAG-ing! 🚀**
