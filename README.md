# Information Retrieval (IR) Engine

A comprehensive information retrieval system built with Flask and Python. This project implements modern IR techniques including indexing, ranking, query expansion, and snippet generation for efficient document search and retrieval.

## Features

- **Inverted Indexing**: Fast document retrieval using inverted index structures
- **TF-IDF Ranking**: Relevance-based document ranking using TF-IDF scoring
- **Query Expansion**: Synonym-based query expansion to improve search recall
- **Spell Checking**: Automatic spell correction for user queries
- **Snippet Generation**: Extract relevant text snippets from documents
- **Vector Model**: Support for advanced vector-based retrieval models
- **Index Compression**: Optimized storage using compression techniques
- **Web Interface**: User-friendly Flask web application for searching documents
- **Evaluation Tools**: Built-in evaluation metrics for IR system performance assessment

## Project Structure

```
├── app.py                         # Main Flask application
├── config.py                      # Configuration settings
├── requirements.txt              # Python dependencies
├── README.md                     # This file
├── data/                         # Data directory
│   ├── documents/               # Collection of documents to index
│   ├── relevance.json           # Relevance judgments for evaluation
│   └── synonyms.txt             # Synonym mappings for query expansion
├── ir/                          # Core IR modules
│   ├── compression.py           # Index compression utilities
│   ├── dictionary.py            # Dictionary and term management
│   ├── engine.py                # Main IR engine
│   ├── inverted_index.py        # Inverted index implementation
│   ├── evaluation.py            # Evaluation metrics (Precision, Recall, etc.)
│   ├── evaluate_runner.py       # Evaluation script runner
│   ├── preprocessing.py         # Text preprocessing and tokenization
│   ├── query_expansion.py       # Query expansion with synonyms
│   ├── ranking.py               # Ranking algorithms
│   ├── snippets.py              # Snippet generation
│   ├── spellcheck.py            # Spell checking and correction
│   └── vector_model.py          # Vector space model implementation
├── static/                       # Static assets
│   └── style.css                # Web interface styling
├── storage/                      # Persisted index and model data
│   ├── compressed_index.json    # Compressed inverted index
│   ├── dictionary.json          # Term dictionary
│   ├── docid_mapping.json       # Document ID mappings
│   ├── inverted_index.json      # Inverted index structure
│   └── tfidf.json               # TF-IDF weights
└── templates/                    # HTML templates
    ├── index.html               # Search interface
    ├── results.html             # Search results page
    └── document.html            # Document view page
```

## Requirements

- Python 3.8+
- Flask 3.0.0
- NLTK 3.8.1
- NumPy 1.26.4

## Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd Ir_main_code
   ```

2. **Create a virtual environment** (recommended)
   ```bash
   # On Windows
   python -m venv venv
   venv\Scripts\activate
   
   # On macOS/Linux
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Download NLTK data** (required for preprocessing)
   ```bash
   python -m nltk.downloader punkt stopwords wordnet averaged_perceptron_tagger
   ```

5. **Prepare your documents**
   - Place text documents in the `data/documents/` directory
   - Ensure files have `.txt` extension

## Running the Project

### Web Application

1. **Start the Flask server**
   ```bash
   python app.py
   ```

2. **Access the web interface**
   - Open your browser and navigate to: `http://localhost:5000`
   - Use the search interface to query your document collection

### Building the Index

The index is automatically built on first run if it doesn't exist. To rebuild the index:

```python
from ir.engine import IREngine
from config import DOCUMENTS_DIR, STORAGE_DIR, ENABLE_STEMMING

engine = IREngine(DOCUMENTS_DIR, STORAGE_DIR, enable_stemming=ENABLE_STEMMING)
engine.build_all()
```

### Evaluating Performance

Run the evaluation suite to assess system performance:

```bash
python -m ir.evaluate_runner
```

This will compute standard IR metrics including:
- Precision
- Recall
- Mean Average Precision (MAP)
- Normalized Discounted Cumulative Gain (NDCG)

## Configuration

Edit `config.py` to customize:
- Document directory path
- Storage directory path
- Number of top results (TOP_K_DEFAULT)
- Stemming enable/disable
- Flask server settings

## Usage Examples

### Search via Web Interface
1. Enter a query in the search box
2. Results display with relevance ranking
3. Click on documents to view full content with highlighted snippets

### Programmatic Usage

```python
from ir.engine import IREngine

# Initialize engine
engine = IREngine('data/documents', 'storage')

# Search for documents
results = engine.search('machine learning', top_k=10)

# Results format: [(doc_id, score, document_text), ...]
for doc_id, score, text in results:
    print(f"Document: {doc_id}, Score: {score:.4f}")
```

## Features in Detail

### Query Expansion
The system automatically expands queries using synonyms defined in `data/synonyms.txt` to improve recall and find more relevant documents.

### Spell Checking
Misspelled queries are automatically corrected to improve search accuracy.

### Snippet Generation
Relevant text snippets are extracted and highlighted from documents to provide context for search results.

### Index Compression
The inverted index is stored in compressed form to reduce storage requirements while maintaining fast retrieval performance.

## Project Statistics

- **Supported Documents**: Plain text files
- **Maximum Query Length**: No limit (automatically processed)
- **Indexing Speed**: Variable based on document collection size
- **Query Response Time**: Typically <100ms for moderate-sized collections

## Contributing

To contribute to this project:

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## License

This project is provided as-is for educational and research purposes.

## Support

For issues, questions, or suggestions, please create an issue in the repository or contact the project maintainers.

## Acknowledgments

- Built with [Flask](https://flask.palletsprojects.com/)
- NLP processing using [NLTK](https://www.nltk.org/)
- Numerical computations with [NumPy](https://numpy.org/)