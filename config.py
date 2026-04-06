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
OPENALEX_QUERY = '("KAN" OR "Kolmogorov-Arnold") AND ("Conformal Prediction" OR "Causal Inference") AND ("Clinical" OR "Risk" OR "ICU" OR "Patient")'
OPENALEX_EMAIL = None  # Set this to get into the polite pool

# LLM Configuration
OLLAMA_MODEL = "llama3.1:8b"  # Alternative: "qwen2.5:14b"
OLLAMA_BASE_URL = "http://localhost:11434"

# Screening Configuration
SCREENING_TEMPERATURE = 0.0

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
