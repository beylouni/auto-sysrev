# Automated Systematic Literature Review Pipeline

An end-to-end Python pipeline for conducting systematic literature reviews using AI-powered screening and extraction.

## Overview

This pipeline automates the systematic review process for research on **Conformalized Kolmogorov-Arnold Networks (KANs), Causal Inference, and Clinical Risk Prediction**.

### Pipeline Stages

1. **Data Ingestion** (`ingestion.py`) - Query OpenAlex API for relevant papers
2. **Automated Screening** (`screening.py`) - AI-based abstract screening using local LLM
3. **PDF Download** (`downloader.py`) - Download open access full-text PDFs
4. **Data Extraction** (`extraction.py`) - Extract structured methodological data from PDFs
5. **Matrix Generation** - Create final reference matrix (CSV/Excel)

## Prerequisites

### System Requirements

- **OS**: macOS (optimized for Apple Silicon M3)
- **Python**: 3.11+
- **Memory**: 16GB+ recommended for LLM inference
- **Ollama**: Local LLM runtime (https://ollama.ai)

### Installation

1. Install Ollama:
```bash
# Download from https://ollama.ai or use Homebrew
brew install ollama
```

2. Pull the target LLM model:
```bash
ollama pull llama3.1:8b
# Alternative: ollama pull qwen2.5:14b
```

3. Install Python dependencies:
```bash
pip install -r requirements.txt
```

## Configuration

Edit `config.py` to customize:

- **Search Query**: Modify `OPENALEX_QUERY` for different research topics
- **LLM Model**: Change `OLLAMA_MODEL` (e.g., `qwen2.5:14b`)
- **Thermal Management**: Adjust `THERMAL_SLEEP_INTERVAL` for your hardware
- **Context Window**: Set `EXTRACTION_CONTEXT_WINDOW` based on model capabilities

### OpenAlex Polite Pool

For faster API access, add your email to `config.py`:
```python
OPENALEX_EMAIL = "your-email@example.com"
```

## Usage

### Run Complete Pipeline

```bash
python main.py
```

### Command-Line Options

```bash
# Limit number of papers
python main.py --max-papers 100

# Skip specific stages (useful for resuming)
python main.py --skip-ingestion
python main.py --skip-screening
python main.py --skip-download

# Adjust logging verbosity
python main.py --log-level DEBUG
```

### Run Individual Modules

Each module can be executed standalone:

```bash
# Ingestion only
python ingestion.py

# Screening only (requires ingested data)
python screening.py

# Download only (requires screened data)
python downloader.py

# Extraction only (requires downloaded PDFs)
python extraction.py
```

## Output Files

All outputs are saved to `data/output/`:

- `ingested_papers.csv` - Raw papers from OpenAlex
- `screened_papers.csv` - Papers that passed AI screening
- `screening_all_results.csv` - Full screening results with rejection reasons
- `final_matrix.csv` - Structured reference matrix
- `final_matrix.xlsx` - Excel version with formatting
- `pipeline_YYYYMMDD_HHMMSS.log` - Detailed execution log

### Final Matrix Columns

- `title`, `authors`, `year`, `doi`
- `proposed_architecture` - Neural network architecture details
- `risk_metrics_used` - Clinical risk metrics/scores
- `causal_inference_method` - Causal inference methodology
- `limitations` - Key limitations identified

## Architecture Details

### Thermal Management

For fanless Apple Silicon systems, the pipeline implements sleep intervals between LLM requests to prevent thermal throttling:

- **Screening**: 15s between papers (configurable)
- **Extraction**: 15s between PDFs (configurable)

### LLM Configuration

**Screening** (abstract-based):
- Context window: Default (~2K tokens)
- Temperature: 0.0 (deterministic)
- Output: Structured JSON via Pydantic schema

**Extraction** (full-text):
- Context window: 16,384 tokens (extended)
- Temperature: 0.0 (deterministic)
- Output: Structured JSON via Pydantic schema

### Error Handling

- Network timeouts with retry logic
- PDF parsing fallbacks
- Structured logging for debugging
- Graceful degradation (missing abstracts, failed downloads)

## Troubleshooting

### Ollama Connection Issues

```bash
# Check if Ollama is running
ollama list

# Start Ollama if not running
ollama serve
```

### Model Not Found

```bash
# Pull the required model
ollama pull llama3.1:8b
```

### Memory Issues

- Reduce `EXTRACTION_CONTEXT_WINDOW` in `config.py`
- Increase `THERMAL_SLEEP_INTERVAL` to 30+ seconds
- Process smaller batches using `--max-papers`

### PDF Download Failures

- Check if papers are truly open access
- Increase `PDF_REQUEST_TIMEOUT` in `config.py`
- Some publishers may block automated downloads

## Customization

### Modify Screening Criteria

Edit the prompt in `screening.py`:
```python
SCREENING_PROMPT_TEMPLATE = """
Your custom inclusion/exclusion criteria here...
"""
```

### Change Extraction Fields

Update the Pydantic schema in `extraction.py`:
```python
class ExtractionResult(BaseModel):
    your_custom_field: str = Field(...)
```

## Performance

Typical execution times (Apple Silicon M3, 32GB RAM):

- Ingestion: ~30 seconds (200 papers)
- Screening: ~50 minutes (200 papers, 15s intervals)
- Download: ~10 minutes (assuming 50% OA availability)
- Extraction: ~25 minutes (50 papers, 15s intervals)

**Total**: ~90 minutes for 200 papers → 50 extracted

## License

This pipeline is provided as-is for research purposes.

## Citation

If you use this pipeline in your research, please cite:

```bibtex
@software{systematic_review_pipeline,
  title = {Automated Systematic Literature Review Pipeline},
  year = {2026},
  note = {AI-powered pipeline for systematic reviews}
}
```
