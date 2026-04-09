"""Configuration settings for the systematic review pipeline."""

from pathlib import Path

# Directories
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
PDF_DIR = DATA_DIR / "pdfs"
OUTPUT_DIR = DATA_DIR / "output"

# Create directories
DATA_DIR.mkdir(exist_ok=True)
PDF_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

# OpenAlex Query Configuration
# Equivalente OpenAlex da sua string de busca na Seção 3.2.2
OPENALEX_QUERY = '("machine learning" OR "deep learning" OR "Kolmogorov-Arnold Networks" OR "KANs") AND ("interpretable" OR "explainable" OR "uncertainty quantification" OR "conformal prediction" OR "causal inference" OR "fairness") AND ("healthcare" OR "clinical" OR "MIMIC-IV" OR "ICU")'
OPENALEX_SEMANTIC_QUERY = "Kolmogorov-Arnold Networks and conformal prediction for causal survival analysis in intensive care"
OPENALEX_EMAIL = "llbfarias@inf.ufrgs.br"  # Set this to get into the polite pool

# LLM Configuration
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_MODEL = "gemma4:e4b"

# Screening Configuration
SCREENING_TEMPERATURE = 1.0       # Gemma 4 pede Temp 1.0 para o "Thinking" brilhar

# Extraction Configuration
EXTRACTION_CONTEXT_WINDOW = 16384
EXTRACTION_TEMPERATURE = 0.0

# Thermal Management (for Apple Silicon fanless systems)
THERMAL_SLEEP_INTERVAL = 15  # seconds between heavy LLM requests

# PDF Download Configuration
PDF_REQUEST_TIMEOUT = 30  # seconds
PDF_DOWNLOAD_DELAY = 2  # seconds between requests

# Output Files
INGESTED_DATA_CSV = OUTPUT_DIR / "ingested_papers.csv"
SCREENED_DATA_CSV = OUTPUT_DIR / "screened_papers.csv"
FINAL_MATRIX_CSV = OUTPUT_DIR / "final_matrix.csv"
FINAL_MATRIX_EXCEL = OUTPUT_DIR / "final_matrix.xlsx"
