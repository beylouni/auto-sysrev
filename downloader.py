"""PDF retrieval module for downloading open access papers."""
import hashlib
import logging
import time
import re
from pathlib import Path
import requests
import pandas as pd
from config import (
    PDF_DIR,
    PDF_REQUEST_TIMEOUT,
    PDF_DOWNLOAD_DELAY,
)

logger = logging.getLogger(__name__)


def sanitize_filename(doi: str, title: str = "") -> str:
    """Sanitize DOI or title to create a safe filename."""
    # Se o DOI não existe (NaN, float, ou vazio), usa um hash do título
    if pd.isna(doi) or not doi:
        hash_title = hashlib.md5(str(title).encode('utf-8')).hexdigest()[:10]
        return f"no_doi_paper_{hash_title}.pdf"
        
    # Se for texto, limpa o prefixo do DOI
    doi_str = str(doi).replace("https://doi.org/", "")
    # Substitui barras e caracteres estranhos por underscore
    safe_name = "".join([c if c.isalnum() else "_" for c in doi_str])
    return f"{safe_name}.pdf"


def download_pdf(row: pd.Series, save_path: Path) -> bool:
    """
    Download PDF natively using PyAlex w.pdf.download().

    Args:
        row: Pandas Series representing the paper metadata
        save_path: Path to save the PDF

    Returns:
        True if successful, False otherwise
    """
    # Skip if already downloaded
    if save_path.exists():
        logger.info(f"  PDF already exists: {save_path.name}")
        return True

    try:
        from pyalex import Works
        openalex_id = row.get("openalex_id")
        
        # We need the OpenAlex ID to fetch the internal PDF data
        if pd.isna(openalex_id) or not openalex_id:
            logger.warning("  ✗ Missing OpenAlex ID. Cannot use native PDF download.")
            return False

        # Clean the ID string (e.g. from https://openalex.org/W2741809807 to W2741809807)
        short_id = str(openalex_id).replace("https://openalex.org/", "")
        
        # Recupera o objeto Work diretamente
        w = Works()[short_id]
        
        if hasattr(w, "pdf") and w.pdf:
            w.pdf.download(str(save_path))
            logger.info(f"  ✓ Downloaded via PyAlex native PDF: {save_path.name}")
            return True
        else:
            logger.warning(f"  ✗ PyAlex native PDF property not available for this paper.")
            return False

    except Exception as e:
        logger.error(f"  ✗ Unexpected error fetching native PDF: {e}")
        return False


def download_papers(df: pd.DataFrame) -> pd.DataFrame:
    """
    Download PDFs for all papers with OA URLs.

    Args:
        df: DataFrame with screened papers

    Returns:
        DataFrame with added 'pdf_path' column
    """
    logger.info(f"Starting PDF download for {len(df)} papers")

    # Filter papers with OA URLs
    df_with_urls = df[df["oa_url"].notna()].copy()
    logger.info(f"Papers with OA URLs: {len(df_with_urls)}")

    download_results = []

    for idx, row in df_with_urls.iterrows():
        logger.info(f"Processing paper {idx + 1}/{len(df_with_urls)}: {row['title'][:60]}...")

        # Generate filename from DOI
        filename = sanitize_filename(row["doi"])
        if not filename:
            logger.warning(f"  ✗ Could not generate filename (no DOI)")
            download_results.append({
                "doi": row["doi"],
                "pdf_downloaded": False,
                "pdf_path": None
            })
            continue

        save_path = PDF_DIR / filename

        # Download PDF using PyAlex
        success = download_pdf(row, save_path)

        download_results.append({
            "doi": row["doi"],
            "pdf_downloaded": success,
            "pdf_path": str(save_path) if success else None
        })

        # Polite delay between requests
        if idx < len(df_with_urls) - 1:
            time.sleep(PDF_DOWNLOAD_DELAY)

    # Merge results back to DataFrame
    results_df = pd.DataFrame(download_results)
    df_merged = df.merge(results_df, on="doi", how="left")

    # Fill NaN for papers without OA URLs
    df_merged["pdf_downloaded"] = df_merged["pdf_downloaded"].fillna(False)

    logger.info(f"\nDownload Summary:")
    logger.info(f"  Total papers: {len(df)}")
    logger.info(f"  Papers with OA URLs: {len(df_with_urls)}")
    logger.info(f"  Successfully downloaded: {df_merged['pdf_downloaded'].sum()}")

    return df_merged


if __name__ == "__main__":
    # Configure logging for standalone execution
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )

    from config import SCREENED_DATA_CSV

    # Load screened data
    df = pd.read_csv(SCREENED_DATA_CSV)
    logger.info(f"Loaded {len(df)} screened papers")

    # Download PDFs
    df_with_pdfs = download_papers(df)

    # Save updated DataFrame
    df_with_pdfs.to_csv(SCREENED_DATA_CSV, index=False)
    logger.info(f"Updated {SCREENED_DATA_CSV} with download status")
