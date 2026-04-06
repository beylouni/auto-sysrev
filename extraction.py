"""Full-text extraction and matrix generation module."""

import logging
import time
from pathlib import Path
from typing import Optional
import pandas as pd
from pydantic import BaseModel, Field
import fitz  # PyMuPDF
import ollama
from config import (
    OLLAMA_MODEL,
    EXTRACTION_CONTEXT_WINDOW,
    EXTRACTION_TEMPERATURE,
    THERMAL_SLEEP_INTERVAL,
    FINAL_MATRIX_CSV,
    FINAL_MATRIX_EXCEL,
)

logger = logging.getLogger(__name__)


class ExtractionResult(BaseModel):
    """Pydantic schema for structured extraction from full text."""

    proposed_architecture: str = Field(
        description="Description of the proposed neural network architecture, "
                   "specifically focusing on KAN or related structures"
    )
    risk_metrics_used: str = Field(
        description="Clinical risk metrics, scores, or outcomes used in the study "
                   "(e.g., APACHE, SOFA, mortality, length of stay)"
    )
    causal_inference_method: str = Field(
        description="Causal inference methodology employed (e.g., propensity scores, "
                   "instrumental variables, do-calculus, counterfactual reasoning)"
    )
    limitations: str = Field(
        description="Key limitations mentioned by the authors regarding their approach"
    )


EXTRACTION_PROMPT_TEMPLATE = """You are an expert research assistant extracting methodological details from a paper on Conformalized Kolmogorov-Arnold Networks, Causal Inference, and Clinical Risk Prediction.

**Task:** Extract the following structured information from the paper:

1. **Proposed Architecture**: Describe the neural network architecture, focusing on KAN-specific details
2. **Risk Metrics Used**: Identify clinical risk metrics, scores, or outcome measures
3. **Causal Inference Method**: Describe the causal inference methodology employed
4. **Limitations**: Summarize key limitations mentioned by the authors

**Instructions:**
- Be specific and technical
- Quote exact metric names when possible
- If information is not present, state "Not mentioned" or "Not applicable"
- Keep responses focused and concise (2-3 sentences per field)

**Full Paper Text:**

{full_text}

Extract the requested information in structured JSON format.
"""


def extract_text_from_pdf(pdf_path: Path) -> Optional[str]:
    """
    Extract text from PDF using PyMuPDF.

    Args:
        pdf_path: Path to PDF file

    Returns:
        Extracted text or None if extraction fails
    """
    try:
        doc = fitz.open(pdf_path)

        text_parts = []
        for page_num in range(len(doc)):
            page = doc[page_num]
            text_parts.append(page.get_text())

        full_text = "\n".join(text_parts)
        doc.close()

        logger.info(f"  Extracted {len(full_text)} characters from {len(doc)} pages")

        return full_text

    except Exception as e:
        logger.error(f"  Error extracting text from PDF: {e}")
        return None


def extract_from_paper(pdf_path: Path) -> Optional[ExtractionResult]:
    """
    Extract structured information from paper PDF.

    Args:
        pdf_path: Path to PDF file

    Returns:
        ExtractionResult or None if extraction fails
    """
    # Extract text from PDF
    full_text = extract_text_from_pdf(pdf_path)
    if not full_text:
        return None

    # Truncate if too long (conservative limit)
    max_chars = EXTRACTION_CONTEXT_WINDOW * 4  # Rough estimate: ~4 chars per token
    if len(full_text) > max_chars:
        logger.warning(f"  Text too long ({len(full_text)} chars), truncating to {max_chars}")
        full_text = full_text[:max_chars]

    prompt = EXTRACTION_PROMPT_TEMPLATE.format(full_text=full_text)

    try:
        response = ollama.chat(
            model=OLLAMA_MODEL,
            messages=[{"role": "user", "content": prompt}],
            format=ExtractionResult.model_json_schema(),
            options={
                "temperature": EXTRACTION_TEMPERATURE,
                "num_ctx": EXTRACTION_CONTEXT_WINDOW,
            }
        )

        # Parse structured output
        result = ExtractionResult.model_validate_json(
            response["message"]["content"]
        )

        return result

    except Exception as e:
        logger.error(f"  Error during LLM extraction: {e}", exc_info=True)
        return None


def extract_all_papers(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract information from all papers with downloaded PDFs.

    Args:
        df: DataFrame with downloaded papers

    Returns:
        DataFrame with extraction results added
    """
    logger.info(f"Starting extraction for papers with PDFs")

    # Filter papers with downloaded PDFs
    df_with_pdfs = df[df["pdf_downloaded"] == True].copy()
    logger.info(f"Papers with PDFs: {len(df_with_pdfs)}")

    extraction_results = []

    for idx, row in df_with_pdfs.iterrows():
        logger.info(f"Extracting paper {idx + 1}/{len(df_with_pdfs)}: {row['title'][:60]}...")

        pdf_path = Path(row["pdf_path"])
        if not pdf_path.exists():
            logger.warning(f"  ✗ PDF file not found: {pdf_path}")
            extraction_results.append({
                "doi": row["doi"],
                "extraction_successful": False,
                "proposed_architecture": None,
                "risk_metrics_used": None,
                "causal_inference_method": None,
                "limitations": None,
            })
            continue

        result = extract_from_paper(pdf_path)

        if result:
            logger.info(f"  ✓ Extraction successful")
            extraction_results.append({
                "doi": row["doi"],
                "extraction_successful": True,
                "proposed_architecture": result.proposed_architecture,
                "risk_metrics_used": result.risk_metrics_used,
                "causal_inference_method": result.causal_inference_method,
                "limitations": result.limitations,
            })
        else:
            logger.warning(f"  ✗ Extraction failed")
            extraction_results.append({
                "doi": row["doi"],
                "extraction_successful": False,
                "proposed_architecture": None,
                "risk_metrics_used": None,
                "causal_inference_method": None,
                "limitations": None,
            })

        # Thermal management: sleep between heavy requests
        if idx < len(df_with_pdfs) - 1:
            time.sleep(THERMAL_SLEEP_INTERVAL)

    # Merge results back to DataFrame
    results_df = pd.DataFrame(extraction_results)
    df_merged = df.merge(results_df, on="doi", how="left")

    # Fill NaN for papers without PDFs
    df_merged["extraction_successful"] = df_merged["extraction_successful"].fillna(False)

    logger.info(f"\nExtraction Summary:")
    logger.info(f"  Total papers: {len(df)}")
    logger.info(f"  Papers with PDFs: {len(df_with_pdfs)}")
    logger.info(f"  Successful extractions: {df_merged['extraction_successful'].sum()}")

    return df_merged


def generate_final_matrix(df: pd.DataFrame):
    """
    Generate final reference matrix and export to CSV/Excel.

    Args:
        df: DataFrame with extraction results
    """
    logger.info("Generating final reference matrix")

    # Select columns for final matrix
    matrix_columns = [
        "title",
        "authors",
        "year",
        "doi",
        "proposed_architecture",
        "risk_metrics_used",
        "causal_inference_method",
        "limitations",
        "cited_by_count",
    ]

    # Filter to successfully extracted papers
    final_df = df[df["extraction_successful"] == True][matrix_columns].copy()

    # Save to CSV
    final_df.to_csv(FINAL_MATRIX_CSV, index=False)
    logger.info(f"Saved final matrix to {FINAL_MATRIX_CSV}")

    # Save to Excel with formatting
    final_df.to_excel(FINAL_MATRIX_EXCEL, index=False, engine="openpyxl")
    logger.info(f"Saved final matrix to {FINAL_MATRIX_EXCEL}")

    logger.info(f"\nFinal matrix contains {len(final_df)} papers")


if __name__ == "__main__":
    # Configure logging for standalone execution
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )

    from config import SCREENED_DATA_CSV

    # Load screened data with download status
    df = pd.read_csv(SCREENED_DATA_CSV)
    logger.info(f"Loaded {len(df)} screened papers")

    # Extract from papers
    df_with_extraction = extract_all_papers(df)

    # Generate final matrix
    generate_final_matrix(df_with_extraction)

    # Save complete DataFrame
    df_with_extraction.to_csv(
        SCREENED_DATA_CSV.parent / "complete_pipeline_results.csv",
        index=False
    )
    logger.info("Saved complete pipeline results")
