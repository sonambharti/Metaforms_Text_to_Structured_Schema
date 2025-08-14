# 🔧 API Reference

This document provides comprehensive API documentation for the Metaforms Assignment project, including all functions, parameters, return values, and usage examples.

## 📋 Table of Contents

- [Core Functions](#core-functions)
- [Utility Functions](#utility-functions)
- [CLI Interface](#cli-interface)
- [Configuration](#configuration)
- [Error Handling](#error-handling)
- [Examples](#examples)

## 🎯 Core Functions

### `get_schema_chunks(schema, path="")`

Recursively processes a JSON schema and creates text chunks for vector embedding.

**Parameters:**
- `schema` (Dict[str, Any]): The JSON schema dictionary to process
- `path` (str, optional): Current JSON path for recursion (default: "")

**Returns:**
- `List[Dict[str, Any]]`: List of schema chunks with metadata

**Example:**
```python
schema = {
    "properties": {
        "name": {
            "type": "string",
            "description": "The name of the entity"
        }
    }
}

chunks = get_schema_chunks(schema)
# Returns: [{"path": "name", "key": "name", "content": "Property Name: `name`. Description: The name of the entity. Type: string."}]
```

**Functionality:**
- Traverses schema properties recursively
- Creates descriptive text for each property
- Includes property name, description, type, and constraints
- Handles nested objects and enum values
- Maintains hierarchical path information

---

### `create_or_load_vector_store(schema_chunks, store_path="./chroma_db")`

Creates or loads a ChromaDB vector store for schema chunks.

**Parameters:**
- `schema_chunks` (List[Dict[str, Any]]): List of schema chunks to process
- `store_path` (str, optional): Path to store/load the vector database (default: "./chroma_db")

**Returns:**
- `Chroma`: ChromaDB vector store instance

**Example:**
```python
chunks = get_schema_chunks(schema)
vector_store = create_or_load_vector_store(chunks, "./my_schema_db")
```

**Functionality:**
- Checks if vector store exists at specified path
- Creates new store if none exists
- Loads existing store if found
- Converts schema chunks to vector embeddings
- Stores metadata for efficient retrieval
- Persists database for reuse

---

### `get_top_level_keys(text_content, schema)`

Identifies which top-level schema keys are present in the input text.

**Parameters:**
- `text_content` (str): The input text to analyze
- `schema` (Dict[str, Any]): The JSON schema to match against

**Returns:**
- `List[str]`: List of relevant schema keys found in the text

**Example:**
```python
text = "This is a GitHub Action for building documentation"
schema = {"properties": {"name": {}, "description": {}, "runs": {}}}
keys = get_top_level_keys(text, schema)
# Returns: ["name", "description", "runs"]
```

**Functionality:**
- Extracts top-level keys from schema
- Uses LLM to identify relevant keys in text
- Returns comma-separated list of keys
- Cleans and validates key names

---

### `extract_json_for_key(text_content, key_to_extract, retriever)`

Core RAG function that extracts JSON values for specific schema keys.

**Parameters:**
- `text_content` (str): Full input text content
- `key_to_extract` (str): The schema key to extract data for
- `retriever`: ChromaDB retriever instance

**Returns:**
- `Any`: Extracted JSON value (dict, list, string, number, boolean, or None)

**Example:**
```python
text = "The action name is 'MkDocs Publisher' and it builds documentation"
key = "name"
retriever = vector_store.as_retriever()
value = extract_json_for_key(text, key, retriever)
# Returns: "MkDocs Publisher"
```

**Functionality:**
- Retrieves relevant schema chunks for the key
- Constructs focused extraction prompts
- Generates JSON values using LLM
- Handles JSON parsing and cleanup
- Returns structured data or None on failure

---

## 🛠️ Utility Functions

### `main(text_file, schema_file)`

Main CLI entry point that orchestrates the entire text-to-JSON conversion process.

**Parameters:**
- `text_file` (str): Path to the input text file
- `schema_file` (str): Path to the JSON schema file

**Returns:**
- `None`: Outputs results to console and saves to file

**Example:**
```python
if __name__ == '__main__':
    main("input.txt", "schema.json")
```

**Functionality:**
- Loads text and schema files
- Orchestrates the RAG pipeline
- Handles validation and output
- Provides progress feedback
- Saves results to output directory

---

## 🖥️ CLI Interface

### Command Structure

```bash
python main.py --text-file <text_file> --schema-file <schema_file>
```

### Options

| Option | Type | Required | Description |
|--------|------|----------|-------------|
| `--text-file` | Path | Yes | Path to the unstructured text file |
| `--schema-file` | Path | Yes | Path to the JSON schema file |
| `--help` | Flag | No | Show help message |

### Usage Examples

#### Basic Usage
```bash
python main.py --text-file "input.txt" --schema-file "schema.json"
```

#### Test Case Examples
```bash
# Paper citations
python main.py \
  --text-file "./tests/test-case-1/NIPS-2017-attention-is-all-you-need-Bibtex.txt" \
  --schema-file "./tests/test-case-1/paper citations_schema.json"

# GitHub Actions
python main.py \
  --text-file "./tests/test-case-2/github actions sample input.txt" \
  --schema-file "./tests/test-case-2/github_actions_schema.json"

# Resume conversion
python main.py \
  --text-file "./tests/test-case-3/Sonam_AI_Resume.txt" \
  --schema-file "./tests/test-case-3/convert your resume to this schema.json"
```

---

## ⚙️ Configuration

### Environment Variables

| Variable | Description | Required | Default |
|----------|-------------|----------|---------|
| `GROQ_API_KEY` | Groq API key for LLM access | Yes | None |
| `GROQ_MODEL` | Groq model to use | No | "llama3-70b-8192" |
| `CHROMA_DB_PATH` | Path for vector database | No | "./chroma_db" |
| `EMBEDDING_MODEL` | HuggingFace embedding model | No | "all-MiniLM-L6-v2" |

### Setting Environment Variables

#### Windows PowerShell
```powershell
$env:GROQ_API_KEY="your_api_key_here"
```

#### Windows Command Prompt
```cmd
set GROQ_API_KEY=your_api_key_here
```

#### Linux/Mac
```bash
export GROQ_API_KEY="your_api_key_here"
```

#### Python (temporary)
```python
import os
os.environ["GROQ_API_KEY"] = "your_api_key_here"
```

---

## 🚨 Error Handling

### Common Error Types

#### 1. **File Not Found Errors**
```python
# Error: File not found
FileNotFoundError: [Errno 2] No such file or directory: 'input.txt'

# Solution: Ensure file paths are correct
python main.py --text-file "./correct/path/input.txt" --schema-file "./correct/path/schema.json"
```

#### 2. **API Key Errors**
```python
# Error: Missing API key
ValueError: GROQ_API_KEY environment variable not set

# Solution: Set the environment variable
export GROQ_API_KEY="your_actual_api_key"
```

#### 3. **JSON Schema Errors**
```python
# Error: Invalid JSON schema
json.JSONDecodeError: Expecting property name enclosed in double quotes

# Solution: Validate schema file format
# Ensure schema is valid JSON
```

#### 4. **LLM Response Errors**
```python
# Error: Invalid LLM response
json.JSONDecodeError: Expecting value: line 1 column 1 (char 0)

# Solution: Check LLM API status and response format
# This may indicate LLM service issues
```

### Error Recovery Strategies

1. **Schema Validation Failures**
   - Review generated JSON structure
   - Check schema compliance
   - Verify input text relevance

2. **LLM API Failures**
   - Verify API key validity
   - Check service status
   - Retry with smaller inputs

3. **Vector Store Issues**
   - Clear and rebuild vector database
   - Check disk space and permissions
   - Verify embedding model availability

---

## 📊 Examples

### Complete Pipeline Example

```python
import json
from main import get_schema_chunks, create_or_load_vector_store, get_top_level_keys, extract_json_for_key

# 1. Load schema and text
with open("schema.json", "r") as f:
    schema = json.load(f)
    
with open("input.txt", "r") as f:
    text = f.read()

# 2. Process schema
schema_chunks = get_schema_chunks(schema)
vector_store = create_or_load_vector_store(schema_chunks)

# 3. Identify relevant keys
relevant_keys = get_top_level_keys(text, schema)

# 4. Extract data for each key
result = {}
retriever = vector_store.as_retriever()

for key in relevant_keys:
    if key in schema.get("properties", {}):
        value = extract_json_for_key(text, key, retriever)
        if value is not None:
            result[key] = value

# 5. Validate and output
print(json.dumps(result, indent=2))
```

### Custom Schema Processing

```python
def custom_schema_chunker(schema, custom_rules=None):
    """Custom schema chunking with additional rules"""
    chunks = get_schema_chunks(schema)
    
    if custom_rules:
        # Apply custom processing rules
        for chunk in chunks:
            if custom_rules.get("enhance_descriptions"):
                chunk["content"] += f" Additional context: {custom_rules['enhance_descriptions']}"
    
    return chunks

# Usage
custom_chunks = custom_schema_chunker(schema, {
    "enhance_descriptions": "This is a custom enhancement"
})
```

### Batch Processing

```python
import os
from pathlib import Path

def batch_process(input_dir, schema_file, output_dir):
    """Process multiple text files with the same schema"""
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    # Load schema once
    with open(schema_file, "r") as f:
        schema = json.load(f)
    
    # Process schema
    schema_chunks = get_schema_chunks(schema)
    vector_store = create_or_load_vector_store(schema_chunks)
    
    # Process each text file
    for text_file in input_path.glob("*.txt"):
        with open(text_file, "r") as f:
            text = f.read()
        
        # Process text
        relevant_keys = get_top_level_keys(text, schema)
        result = {}
        retriever = vector_store.as_retriever()
        
        for key in relevant_keys:
            if key in schema.get("properties", {}):
                value = extract_json_for_key(text, key, retriever)
                if value is not None:
                    result[key] = value
        
        # Save result
        output_file = output_path / f"{text_file.stem}_output.json"
        with open(output_file, "w") as f:
            json.dump(result, f, indent=2)

# Usage
batch_process("./input_files", "schema.json", "./output_files")
```

---

## 🔍 Debugging & Troubleshooting

### Debug Mode

Enable debug logging by setting environment variable:
```bash
export DEBUG=1
```

### Common Issues & Solutions

#### 1. **Slow Processing**
- **Cause**: Large schemas or complex text
- **Solution**: Check schema complexity and text length
- **Monitoring**: Watch memory usage and API response times

#### 2. **Poor Extraction Quality**
- **Cause**: Irrelevant schema chunks retrieved
- **Solution**: Adjust retriever parameters (k value)
- **Monitoring**: Review retrieved chunks and extraction prompts

#### 3. **Memory Issues**
- **Cause**: Large vector database or embedding model
- **Solution**: Use smaller embedding models or clear vector store
- **Monitoring**: Monitor memory usage during processing

#### 4. **API Rate Limits**
- **Cause**: Too many LLM calls
- **Solution**: Implement request throttling
- **Monitoring**: Track API call frequency and responses

### Performance Optimization

1. **Vector Store Optimization**
   ```python
   # Increase retrieval accuracy
   retriever = vector_store.as_retriever(search_kwargs={"k": 5})
   
   # Use similarity search
   retriever = vector_store.as_retriever(
       search_type="similarity",
       search_kwargs={"k": 3, "score_threshold": 0.7}
   )
   ```

2. **Batch Processing**
   ```python
   # Process multiple keys in single LLM call
   def batch_extract(text, keys, retriever):
       # Combine multiple keys in single prompt
       combined_prompt = f"Extract for keys: {', '.join(keys)}"
       # Implementation details...
   ```

3. **Caching Strategies**
   ```python
   # Cache vector store
   import pickle
   
   def save_vector_store(vector_store, path):
       with open(path, "wb") as f:
           pickle.dump(vector_store, f)
   
   def load_vector_store(path):
       with open(path, "rb") as f:
           return pickle.load(f)
   ```

---

## 📚 Additional Resources

- **[PROJECT_DOCUMENTATION.md](PROJECT_DOCUMENTATION.md)** - Comprehensive project documentation
- **[DESIGN_DOC.md](DESIGN_DOC.md)** - System architecture and design decisions
- **[implementation_log.md](implementation_log.md)** - Development process and insights
- **[README.md](README.md)** - Project overview and quick start guide

---

**Last Updated**: August 5, 2025  
**Version**: 1.0.0  
**API Version**: v1
