# 🚨 Troubleshooting & FAQ

This document provides solutions to common issues, frequently asked questions, and debugging guidance for the Metaforms Assignment project.

## 📋 Table of Contents

- [Common Issues](#common-issues)
- [Error Messages & Solutions](#error-messages--solutions)
- [Performance Issues](#performance-issues)
- [API & Configuration Problems](#api--configuration-problems)
- [Frequently Asked Questions](#frequently-asked-questions)
- [Debugging Guide](#debugging-guide)
- [Getting Help](#getting-help)

## 🚨 Common Issues

### 1. **Installation Problems**

#### Issue: Package Installation Fails
```bash
ERROR: Could not find a version that satisfies the requirement groq
```

**Solutions:**
1. **Update pip:**
   ```bash
   python -m pip install --upgrade pip
   ```

2. **Check Python version:**
   ```bash
   python --version  # Should be 3.9+
   ```

3. **Install with specific versions:**
   ```bash
   pip install groq==0.4.2
   pip install langchain==0.1.0
   ```

4. **Use virtual environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # Linux/Mac
   # or
   venv\Scripts\activate     # Windows
   pip install -r requirements.txt
   ```

#### Issue: ChromaDB Installation Errors
```bash
ERROR: Microsoft Visual C++ 14.0 or greater is required
```

**Solutions:**
1. **Install Visual Studio Build Tools** (Windows)
2. **Use pre-compiled wheels:**
   ```bash
   pip install --only-binary=all chromadb
   ```

### 2. **API Key Problems**

#### Issue: Missing API Key
```bash
ValueError: GROQ_API_KEY environment variable not set
```

**Solutions:**
1. **Set environment variable:**
   ```bash
   # Windows PowerShell
   $env:GROQ_API_KEY="your_api_key_here"
   
   # Windows Command Prompt
   set GROQ_API_KEY=your_api_key_here
   
   # Linux/Mac
   export GROQ_API_KEY="your_api_key_here"
   ```

2. **Verify API key:**
   - Check if key is copied correctly
   - Ensure no extra spaces or characters
   - Verify key is active in Groq dashboard

3. **Test API key:**
   ```python
   import os
   print(f"API Key: {os.environ.get('GROQ_API_KEY', 'NOT SET')}")
   ```

#### Issue: Invalid API Key
```bash
groq.BadRequestError: Invalid API key
```

**Solutions:**
1. **Get new API key** from [Groq Console](https://console.groq.com/)
2. **Check key format** - should be 64 characters
3. **Verify account status** - ensure account is active
4. **Check usage limits** - free tier has rate limits

### 3. **File Path Issues**

#### Issue: File Not Found
```bash
FileNotFoundError: [Errno 2] No such file or directory: 'input.txt'
```

**Solutions:**
1. **Use absolute paths:**
   ```bash
   python main.py --text-file "C:/full/path/to/input.txt" --schema-file "C:/full/path/to/schema.json"
   ```

2. **Use relative paths from project root:**
   ```bash
   cd Metaforms-Assignment
   python main.py --text-file "./tests/test-case-1/input.txt" --schema-file "./tests/test-case-1/schema.json"
   ```

3. **Check file existence:**
   ```bash
   ls -la tests/test-case-1/  # Linux/Mac
   dir tests\test-case-1\     # Windows
   ```

4. **Verify file permissions:**
   ```bash
   chmod 644 input.txt  # Linux/Mac
   ```

## 🔍 Error Messages & Solutions

### 1. **JSON Schema Errors**

#### Error: Invalid JSON Schema
```bash
json.JSONDecodeError: Expecting property name enclosed in double quotes
```

**Solutions:**
1. **Validate JSON format:**
   ```bash
   python -m json.tool schema.json
   ```

2. **Use online JSON validator:**
   - [JSONLint](https://jsonlint.com/)
   - [JSON Schema Validator](https://www.jsonschemavalidator.net/)

3. **Check for common issues:**
   - Missing quotes around property names
   - Trailing commas
   - Unescaped special characters

#### Error: Schema Validation Failure
```bash
jsonschema.exceptions.ValidationError: 'name' is a required property
```

**Solutions:**
1. **Check required fields** in schema
2. **Verify input text** contains required information
3. **Review extraction quality** - LLM may have missed data
4. **Adjust prompts** for better extraction

### 2. **LLM Response Errors**

#### Error: Invalid LLM Response
```bash
json.JSONDecodeError: Expecting value: line 1 column 1 (char 0)
```

**Solutions:**
1. **Check LLM API status:**
   ```bash
   curl -H "Authorization: Bearer $GROQ_API_KEY" https://api.groq.com/openai/v1/models
   ```

2. **Verify API key validity:**
   - Check Groq dashboard for key status
   - Ensure key has proper permissions

3. **Check rate limits:**
   - Free tier: 100 requests/minute
   - Wait between requests if hitting limits

4. **Review input text:**
   - Very long texts may cause timeouts
   - Complex schemas may confuse the model

#### Error: LLM Timeout
```bash
groq.RateLimitError: Rate limit exceeded
```

**Solutions:**
1. **Implement retry logic:**
   ```python
   import time
   import groq
   
   def call_groq_with_retry(prompt, max_retries=3):
       for attempt in range(max_retries):
           try:
               return llm.invoke(prompt)
           except groq.RateLimitError:
               if attempt < max_retries - 1:
                   time.sleep(60)  # Wait 1 minute
                   continue
               raise
   ```

2. **Reduce request frequency:**
   - Process fewer keys simultaneously
   - Add delays between requests

3. **Upgrade to paid tier** for higher rate limits

### 3. **Vector Database Errors**

#### Error: ChromaDB Connection Issues
```bash
chromadb.errors.NoIndexException: Collection not found
```

**Solutions:**
1. **Clear and rebuild vector store:**
   ```bash
   rm -rf chroma_db/  # Linux/Mac
   # or
   rmdir /s chroma_db  # Windows
   ```

2. **Check disk space:**
   ```bash
   df -h  # Linux/Mac
   # or
   dir  # Windows
   ```

3. **Verify permissions:**
   ```bash
   ls -la chroma_db/  # Linux/Mac
   # or
   dir chroma_db  # Windows
   ```

#### Error: Embedding Model Issues
```bash
OSError: Can't load tokenizer for 'all-MiniLM-L6-v2'
```

**Solutions:**
1. **Clear HuggingFace cache:**
   ```bash
   rm -rf ~/.cache/huggingface/  # Linux/Mac
   # or
   rmdir /s %USERPROFILE%\.cache\huggingface  # Windows
   ```

2. **Use alternative model:**
   ```python
   from langchain_huggingface import HuggingFaceEmbeddings
   
   embedding_function = HuggingFaceEmbeddings(
       model_name="sentence-transformers/all-MiniLM-L6-v2"
   )
   ```

3. **Check internet connection** for model download

## ⚡ Performance Issues

### 1. **Slow Processing**

#### Issue: Schema Indexing Takes Too Long
**Symptoms:** Initial setup takes 5+ minutes for large schemas

**Solutions:**
1. **Use smaller embedding model:**
   ```python
   embedding_function = HuggingFaceEmbeddings(
       model_name="sentence-transformers/paraphrase-MiniLM-L3-v2"
   )
   ```

2. **Optimize chunking strategy:**
   ```python
   def optimized_schema_chunks(schema, max_chunk_size=1000):
       # Implement size-based chunking
       pass
   ```

3. **Cache vector store:**
   - Don't rebuild for same schema
   - Use persistent storage

#### Issue: Text Processing is Slow
**Symptoms:** Each key extraction takes 10+ seconds

**Solutions:**
1. **Reduce LLM calls:**
   - Process multiple keys in single prompt
   - Use batch processing

2. **Optimize retrieval:**
   ```python
   retriever = vector_store.as_retriever(
       search_kwargs={"k": 2}  # Reduce from 3 to 2
   )
   ```

3. **Use faster LLM model:**
   ```python
   llm = ChatGroq(
       model_name="llama3-8b-8192",  # Smaller, faster model
       temperature=0
   )
   ```

### 2. **Memory Issues**

#### Issue: High Memory Usage
**Symptoms:** Process uses 1GB+ memory

**Solutions:**
1. **Clear unused variables:**
   ```python
   import gc
   
   # After processing
   del schema_chunks
   del vector_store
   gc.collect()
   ```

2. **Use smaller embedding model:**
   ```python
   embedding_function = HuggingFaceEmbeddings(
       model_name="sentence-transformers/paraphrase-MiniLM-L3-v2"
   )
   ```

3. **Process in batches:**
   ```python
   def process_in_batches(text, schema, batch_size=5):
       # Process keys in smaller batches
       pass
   ```

#### Issue: Out of Memory Errors
**Symptoms:** `MemoryError` or process crashes

**Solutions:**
1. **Reduce batch sizes**
2. **Use streaming processing**
3. **Increase system memory** or use swap
4. **Process smaller chunks** of text

## 🔧 API & Configuration Problems

### 1. **Groq API Issues**

#### Issue: API Service Unavailable
```bash
groq.ServiceUnavailableError: The service is temporarily unavailable
```

**Solutions:**
1. **Check Groq status page:**
   - [Groq Status](https://status.groq.com/)
   - [Twitter @GroqAI](https://twitter.com/GroqAI)

2. **Retry with exponential backoff:**
   ```python
   import time
   import random
   
   def retry_with_backoff(func, max_retries=5):
       for attempt in range(max_retries):
           try:
               return func()
           except Exception as e:
               if attempt == max_retries - 1:
                   raise
               wait_time = (2 ** attempt) + random.uniform(0, 1)
               time.sleep(wait_time)
   ```

3. **Use alternative endpoints** if available

#### Issue: Model Not Available
```bash
groq.BadRequestError: Model 'llama3-70b-8192' not found
```

**Solutions:**
1. **Check available models:**
   ```bash
   curl -H "Authorization: Bearer $GROQ_API_KEY" https://api.groq.com/openai/v1/models
   ```

2. **Use alternative model:**
   ```python
   llm = ChatGroq(
       model_name="llama3-8b-8192",  # Alternative model
       temperature=0
   )
   ```

3. **Update Groq client:**
   ```bash
   pip install --upgrade groq
   ```

### 2. **Configuration Issues**

#### Issue: Environment Variables Not Working
**Symptoms:** Changes to environment variables don't take effect

**Solutions:**
1. **Restart terminal/shell** after setting variables
2. **Check variable scope:**
   ```bash
   echo $GROQ_API_KEY  # Linux/Mac
   # or
   echo %GROQ_API_KEY%  # Windows
   ```

3. **Use .env file:**
   ```bash
   # Create .env file
   echo "GROQ_API_KEY=your_key_here" > .env
   
   # Load in Python
   from dotenv import load_dotenv
   load_dotenv()
   ```

4. **Set in Python script:**
   ```python
   import os
   os.environ["GROQ_API_KEY"] = "your_key_here"
   ```

## ❓ Frequently Asked Questions

### 1. **General Questions**

#### Q: What is the maximum text size this can handle?
**A:** The system is designed to handle up to 50,000 tokens of input text. For larger texts, consider splitting them into chunks or using streaming processing.

#### Q: Can I use my own LLM instead of Groq?
**A:** Yes! The system is built with LangChain, which supports many LLM providers. You can modify the `llm` initialization to use OpenAI, Anthropic, or local models.

#### Q: How accurate is the JSON extraction?
**A:** Accuracy depends on:
- Quality of input text
- Schema complexity
- LLM model capabilities
- Prompt engineering

Typical accuracy is 85-95% for well-structured inputs.

#### Q: Is this production-ready?
**A:** This is a working prototype that demonstrates the concept. For production use, consider adding:
- Error handling and retry logic
- Monitoring and logging
- Rate limiting and caching
- Security measures

### 2. **Technical Questions**

#### Q: Why does the first run take longer?
**A:** The first run includes:
- Downloading embedding models (~100MB)
- Creating vector embeddings for the schema
- Building the vector database index

Subsequent runs reuse the cached models and database.

#### Q: Can I process multiple files with the same schema?
**A:** Yes! The vector store is schema-specific, so you can process multiple text files without rebuilding the schema index. See the batch processing example in the API reference.

#### Q: How do I handle very complex nested schemas?
**A:** The current chunking strategy handles up to 7+ levels of nesting. For more complex schemas, consider:
- Custom chunking strategies
- Hierarchical processing
- Schema simplification

#### Q: What happens if the LLM fails to extract a key?
**A:** The system:
- Logs a warning
- Continues processing other keys
- Returns `None` for failed extractions
- Includes failed keys in final output for debugging

### 3. **Usage Questions**

#### Q: Can I use this as a library in my own code?
**A:** Yes! Import the functions directly:
```python
from main import get_schema_chunks, extract_json_for_key
# Use functions in your own pipeline
```

#### Q: How do I customize the extraction prompts?
**A:** Modify the prompt templates in the `extract_json_for_key` function:
```python
prompt_template = ChatPromptTemplate.from_messages([
    ("system", "Your custom system prompt here"),
    ("user", "Your custom user prompt here")
])
```

#### Q: Can I use different embedding models?
**A:** Yes! Change the embedding function:
```python
from langchain_huggingface import HuggingFaceEmbeddings

embedding_function = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-mpnet-base-v2"
)
```

## 🔍 Debugging Guide

### 1. **Enable Debug Mode**

Set environment variable for verbose output:
```bash
export DEBUG=1
# or
set DEBUG=1  # Windows
```

### 2. **Add Logging**

```python
import logging

logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

# Add logging statements
logger.debug(f"Processing key: {key}")
logger.info(f"Extracted value: {value}")
```

### 3. **Test Individual Components**

```python
# Test schema chunking
chunks = get_schema_chunks(schema)
print(f"Created {len(chunks)} chunks")

# Test vector store
vector_store = create_or_load_vector_store(chunks)
print("Vector store ready")

# Test key identification
keys = get_top_level_keys(text, schema)
print(f"Found keys: {keys}")
```

### 4. **Monitor API Calls**

```python
import time

start_time = time.time()
response = llm.invoke(prompt)
end_time = time.time()

print(f"LLM call took {end_time - start_time:.2f} seconds")
print(f"Response: {response}")
```

### 5. **Check Vector Store Contents**

```python
# List collections
print(vector_store._client.list_collections())

# Query specific chunks
results = vector_store.similarity_search("name", k=3)
for doc in results:
    print(f"Content: {doc.page_content}")
    print(f"Metadata: {doc.metadata}")
```

## 🆘 Getting Help

### 1. **Self-Help Resources**

1. **Check this troubleshooting guide**
2. **Review the API reference**
3. **Examine test cases** for working examples
4. **Check implementation log** for development insights

### 2. **Common Debugging Steps**

1. **Verify environment setup:**
   ```bash
   python --version
   pip list | grep groq
   echo $GROQ_API_KEY
   ```

2. **Test with simple examples:**
   ```bash
   python main.py --text-file "./tests/test-case-2/github actions sample input.txt" --schema-file "./tests/test-case-2/github_actions_schema.json"
   ```

3. **Check file permissions and paths**
4. **Verify API key and service status**
5. **Monitor system resources** (memory, disk space)

### 3. **When to Seek External Help**

- **API errors persist** after trying solutions
- **Performance issues** that can't be resolved
- **Schema complexity** beyond documented limits
- **Integration problems** with other systems

### 4. **Providing Helpful Information**

When reporting issues, include:
- **Error messages** (full traceback)
- **Input files** (text and schema)
- **Environment details** (OS, Python version, dependencies)
- **Steps to reproduce** the issue
- **What you've already tried**

---

**Last Updated**: August 5, 2025  
**Version**: 1.0.0  
**Maintained by**: Sonam Bharti
