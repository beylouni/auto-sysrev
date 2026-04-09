import logging
import re # Adicione este import no topo do arquivo se não estiver lá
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
    """Pydantic schema aligned with Thesis RQs for clinical risk prediction."""

    dataset_used: str = Field(
        description="Which datasets were used? (e.g., MIMIC-IV, eICU, synthetic data)"
    )
    evaluation_metrics: str = Field(
        description="Metrics used for discriminative effectiveness (e.g., AUC, AUPRC) and algorithmic fairness/equity (e.g., Disparate Impact, Equalized Odds)."
    )
    interpretability_approach: str = Field(
        description="How is interpretability achieved? Is it post-hoc (SHAP, LIME) or inherent/glass-box (decision trees, generalized additive models, splines)?"
    )
    kan_utilization: str = Field(
        description="If Kolmogorov-Arnold Networks (KANs) are used, how do they compare empirically to traditional architectures (e.g., MLPs)? If not used, reply 'Not applicable'."
    )
    conformal_prediction_strategy: str = Field(
        description="How is uncertainty quantified? Details on Conformal Prediction strategies (e.g., Split/Inductive, Mondrian) and metrics like marginal/conditional coverage."
    )
    causal_survival_analysis: str = Field(
        description="Methods used for causal inference, Individual Treatment Effect (ITE), Doubly Robust estimators (TMLE), or handling right-censored survival data."
    )
    key_limitations: str = Field(
        description="Main limitations identified by the authors."
    )

EXTRACTION_PROMPT_TEMPLATE = """You are an expert research assistant for a Systematic Literature Review.

**Full Paper Text (First 12 Pages):**

{full_text}

=========================================
**CRITICAL INSTRUCTIONS:**
Based on the text above, extract the methodological details. 
- Focus specifically on the Intensive Care/Clinical Risk context if mentioned.
- If information is missing, write "Not mentioned".

You MUST respond with ONLY a valid JSON object matching the exact schema below. Do NOT include greetings, introductions, or explanations like "Based on the text...". 
START AND END YOUR RESPONSE EXACTLY WITH THIS JSON STRUCTURE:

{{
  "dataset_used": "...",
  "evaluation_metrics": "...",
  "interpretability_approach": "...",
  "kan_utilization": "...",
  "conformal_prediction_strategy": "...",
  "causal_survival_analysis": "...",
  "key_limitations": "..."
}}
"""


def extract_text_from_pdf(pdf_path: Path) -> Optional[str]:
    """
    Extract text from the first 12 pages of the PDF to save memory.
    """
    try:
        doc = fitz.open(pdf_path)

        text_parts = []
        max_pages = min(len(doc), 12) 
        
        for page_num in range(max_pages):
            page = doc[page_num]
            text_parts.append(page.get_text())

        full_text = "\n".join(text_parts)
        total_pages = len(doc)
        doc.close()

        logger.info(f"  Extracted {len(full_text)} characters from the first {max_pages} pages (out of {total_pages})")

        return full_text

    except Exception as e:
        logger.error(f"  Error extracting text from PDF: {e}")
        return None


def extract_from_paper(pdf_path: Path) -> Optional[ExtractionResult]:
    """
    Extract structured information from paper PDF.
    """
    import json
    import re
    
    full_text = extract_text_from_pdf(pdf_path)
    if not full_text:
        return None

    max_chars = EXTRACTION_CONTEXT_WINDOW * 4 
    if len(full_text) > max_chars:
        logger.warning(f"  Text too long ({len(full_text)} chars), truncating to {max_chars}")
        full_text = full_text[:max_chars]

    prompt = EXTRACTION_PROMPT_TEMPLATE.format(full_text=full_text)

    try:
        response = ollama.chat(
            model=OLLAMA_MODEL,
            messages=[{"role": "user", "content": prompt}],
            format="json",
            options={
                "temperature": EXTRACTION_TEMPERATURE,
                "num_ctx": EXTRACTION_CONTEXT_WINDOW,
            }
        )

        raw_content = response["message"]["content"]
        json_match = re.search(r'\{.*\}', raw_content, re.DOTALL)
        
        clean_json_str = json_match.group(0) if json_match else raw_content

        try:
            # Tentativa 1: Validação estrita do Pydantic (Cenário ideal)
            result = ExtractionResult.model_validate_json(clean_json_str)
            return result
        except Exception as strict_error:
            # Tentativa 2: Resgate tolerante a falhas (Quando o LLM inventa as próprias chaves)
            logger.debug(f"Strict validation failed, attempting loose parsing. Error: {strict_error}")
            data = json.loads(clean_json_str)
            
            # Pega as chaves rebeldes dele ou joga um valor padrão
            result = ExtractionResult(
                dataset_used=str(data.get("dataset_used", data.get("dataset", "Not mentioned"))),
                evaluation_metrics=str(data.get("evaluation_metrics", data.get("metrics", "Not mentioned"))),
                interpretability_approach=str(data.get("interpretability_approach", data.get("interpretability", "Not mentioned"))),
                kan_utilization=str(data.get("kan_utilization", data.get("kan", "Not applicable"))),
                conformal_prediction_strategy=str(data.get("conformal_prediction_strategy", data.get("conformal", "Not mentioned"))),
                causal_survival_analysis=str(data.get("causal_survival_analysis", data.get("causal", "Not mentioned"))),
                key_limitations=str(data.get("key_limitations", data.get("limitations", "Not mentioned")))
            )
            return result

    except Exception as e:
        logger.error(f"  Error during LLM extraction: {e}", exc_info=True)
        return None


def extract_all_papers(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract information from all papers with downloaded PDFs.
    """
    logger.info(f"Starting extraction for papers with PDFs")

    results = []

    df_with_pdfs = df[df["pdf_downloaded"] == True].copy()
    
    if df_with_pdfs.empty:
        logger.warning("No PDFs available for extraction. Skipping LLM processing.")
        df["extraction_successful"] = False
        return df

    logger.info(f"Papers with PDFs: {len(df_with_pdfs)}")

    records = df_with_pdfs.to_dict('records')

    for idx, row in enumerate(records):
        logger.info(f"Extracting paper {idx + 1}/{len(records)}: {row['title'][:60]}...")

        pdf_path = Path(row["pdf_path"])
        if not pdf_path.exists():
            logger.warning(f"  ✗ PDF file not found: {pdf_path}")
            row["extraction_successful"] = False
            results.append(row)
            continue

        result = extract_from_paper(pdf_path)

        if result:
            logger.info("  ✓ Extraction successful")
            row.update({
                "extraction_successful": True,
                "dataset_used": getattr(result, "dataset_used", "Not mentioned"),
                "evaluation_metrics": getattr(result, "evaluation_metrics", "Not mentioned"),
                "interpretability_approach": getattr(result, "interpretability_approach", "Not mentioned"),
                "kan_utilization": getattr(result, "kan_utilization", "Not mentioned"),
                "conformal_prediction_strategy": getattr(result, "conformal_prediction_strategy", "Not mentioned"),
                "causal_survival_analysis": getattr(result, "causal_survival_analysis", "Not mentioned"),
                "key_limitations": getattr(result, "key_limitations", "Not mentioned")
            })
        else:
            logger.error("  ✗ Extraction failed")
            row["extraction_successful"] = False

        results.append(row)

        if idx < len(records) - 1:
            time.sleep(THERMAL_SLEEP_INTERVAL)

    extracted_df = pd.DataFrame(results)
    
    df_merged = pd.merge(
        df, 
        extracted_df[['doi', 'extraction_successful', 'dataset_used', 'evaluation_metrics', 'interpretability_approach', 'kan_utilization', 'conformal_prediction_strategy', 'causal_survival_analysis', 'key_limitations']], 
        on="doi", 
        how="left"
    )

    df_merged["extraction_successful"] = df_merged["extraction_successful"].fillna(False)

    logger.info(f"\nExtraction Summary:")
    logger.info(f"  Total eligible papers: {len(df)}")
    logger.info(f"  Papers with PDFs: {len(df_with_pdfs)}")
    logger.info(f"  Successful extractions: {df_merged['extraction_successful'].sum()}")

    return df_merged


def generate_final_matrix(df: pd.DataFrame):
    """
    Generate final reference matrix and export to CSV/Excel.
    """
    logger.info("Generating final reference matrix")

    matrix_columns = [
        "title",
        "authors",
        "year",
        "doi",
        "dataset_used",
        "evaluation_metrics",
        "interpretability_approach",
        "kan_utilization",
        "conformal_prediction_strategy",
        "causal_survival_analysis",
        "key_limitations",
        "cited_by_count",
    ]

    final_df = df[df["extraction_successful"] == True][matrix_columns].copy()

    final_df.to_csv(FINAL_MATRIX_CSV, index=False)
    logger.info(f"Saved final matrix to {FINAL_MATRIX_CSV.name}")

    final_df = final_df.replace(r'[\x00-\x08\x0b-\x0c\x0e-\x1f]', '', regex=True)

    final_df.to_excel(FINAL_MATRIX_EXCEL, index=False, engine="openpyxl")
    logger.info(f"Saved final matrix to {FINAL_MATRIX_EXCEL.name}")

    logger.info(f"\nFinal matrix contains {len(final_df)} papers")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    from config import SCREENED_DATA_CSV
    
    if SCREENED_DATA_CSV.exists():
        df = pd.read_csv(SCREENED_DATA_CSV)
        logger.info(f"Loaded {len(df)} screened papers")
        df_with_extraction = extract_all_papers(df)
        generate_final_matrix(df_with_extraction)
        df_with_extraction.to_csv(SCREENED_DATA_CSV.parent / "complete_pipeline_results.csv", index=False)
        logger.info("Saved complete pipeline results")
    else:
        logger.error("Screened data CSV not found.")