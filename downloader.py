"""PDF retrieval module for downloading open access papers."""
import hashlib
import logging
import time
import requests
from pathlib import Path
from typing import Dict, Any, List
import pandas as pd
from config import (
    PDF_DIR,
    PDF_REQUEST_TIMEOUT,
    PDF_DOWNLOAD_DELAY,
)

logger = logging.getLogger(__name__)

class PDFDownloader:
    """Downloads PDF full texts for eligible Open Access papers."""

    def download_papers(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Download PDFs for all papers with OA URLs.

        Args:
            df: DataFrame with screened papers

        Returns:
            DataFrame with added 'pdf_path' column
        """
        logger.info(f"Starting PDF download for {len(df)} papers")

        df_with_urls: pd.DataFrame = df[df["oa_url"].notna()].copy()
        logger.info(f"Papers with OA URLs: {len(df_with_urls)}")

        download_results: List[Dict[str, Any]] = []

        for idx, row in df_with_urls.iterrows():
            logger.info(f"Processing paper {idx + 1}/{len(df_with_urls)}: {str(row.get('title', ''))[:60]}...")

            filename: str = self.__sanitize_filename(str(row.get("doi", "")), str(row.get("title", "")))
            if not filename:
                logger.warning(f"  ✗ Could not generate filename (no DOI)")
                download_results.append({
                    "doi": row["doi"],
                    "pdf_downloaded": False,
                    "pdf_path": None
                })
                continue

            save_path: Path = PDF_DIR / filename
            success: bool = self.__download_pdf(str(row.get("oa_url", "")), save_path)

            download_results.append({
                "doi": row["doi"],
                "pdf_downloaded": success,
                "pdf_path": str(save_path) if success else None
            })

            if idx < len(df_with_urls) - 1:
                time.sleep(PDF_DOWNLOAD_DELAY)

        results_df: pd.DataFrame = pd.DataFrame(download_results)
        df_merged: pd.DataFrame = df.merge(results_df, on="doi", how="left")
        df_merged["pdf_downloaded"] = df_merged["pdf_downloaded"].fillna(False)

        logger.info(f"\nDownload Summary:")
        logger.info(f"  Total papers: {len(df)}")
        logger.info(f"  Papers with OA URLs: {len(df_with_urls)}")
        logger.info(f"  Successfully downloaded: {df_merged['pdf_downloaded'].sum()}")

        return df_merged

    def __sanitize_filename(self, doi: str, title: str = "") -> str:
        """Sanitize DOI or title to create a safe filename."""
        if not doi or doi.lower() == "nan":
            hash_title: str = hashlib.md5(title.encode('utf-8')).hexdigest()[:10]
            return f"no_doi_paper_{hash_title}.pdf"
            
        doi_str: str = doi.replace("https://doi.org/", "")
        safe_name: str = "".join([c if c.isalnum() else "_" for c in doi_str])
        return f"{safe_name}.pdf"

    def __download_pdf(self, url: str, save_path: Path) -> bool:
        """
        Download PDF from URL with error handling.

        Args:
            url: URL to download from
            save_path: Path to save the PDF

        Returns:
            True if successful, False otherwise
        """
        if save_path.exists():
            logger.info(f"  PDF already exists: {save_path.name}")
            return True

        try:
            headers: Dict[str, str] = {
                "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                             "AppleWebKit/537.36 (KHTML, like Gecko) "
                             "Chrome/91.0.4472.124 Safari/537.36"
            }

            response: requests.Response = requests.get(
                url,
                timeout=PDF_REQUEST_TIMEOUT,
                headers=headers,
                allow_redirects=True
            )

            content_type: str = response.headers.get("Content-Type", "")
            if "application/pdf" not in content_type.lower():
                logger.warning(f"  URL does not return PDF (Content-Type: {content_type})")
                return False

            with open(save_path, "wb") as f:
                f.write(response.content)

            logger.info(f"  ✓ Downloaded: {save_path.name} ({len(response.content) / 1024:.1f} KB)")
            return True

        except requests.exceptions.Timeout:
            logger.error(f"  ✗ Timeout downloading from {url}")
            return False
        except requests.exceptions.RequestException as e:
            logger.error(f"  ✗ Request error: {e}")
            return False
        except Exception as e:
            logger.error(f"  ✗ Unexpected error: {e}")
            return False

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )

    from config import SCREENED_DATA_CSV

    df = pd.read_csv(SCREENED_DATA_CSV)
    logger.info(f"Loaded {len(df)} screened papers")

    downloader = PDFDownloader()
    df_with_pdfs = downloader.download_papers(df)

    df_with_pdfs.to_csv(SCREENED_DATA_CSV, index=False)
    logger.info(f"Updated {SCREENED_DATA_CSV} with download status")
