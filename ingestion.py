"""Data ingestion module using OpenAlex API."""

import logging
from typing import Optional, Dict, Any, List
import pandas as pd
from pyalex import Works, config as pyalex_config
from config import OPENALEX_EMAIL, INGESTED_DATA_CSV
from config_loader import ConfigLoader

logger = logging.getLogger(__name__)

class OpenAlexIngestor:
    """Ingests data from OpenAlex API based on the loaded configuration."""

    def ingest_papers(self) -> pd.DataFrame:
        """
        Query OpenAlex API and retrieve paper metadata.

        Returns:
            DataFrame containing paper metadata
        """
        self.__setup_pyalex()
        config_loader = ConfigLoader()
        config = config_loader.load_config()
        openalex_query: str = config.get("openalex_query", "")
        max_results: int = config.get("max_papers", 200)

        logger.info(f"Querying OpenAlex with: {openalex_query}")
        logger.info(f"Max results: {max_results}")

        try:
            pager = Works().search(openalex_query).paginate(per_page=200)
            
            papers: List[Dict[str, Any]] = []
            for page in pager:
                for work in page:
                    metadata: Dict[str, Any] = self.__extract_paper_metadata(work)

                    if metadata["abstract"]:
                        metadata["abstract"] = self.__reconstruct_abstract(metadata["abstract"])
                    else:
                        metadata["abstract"] = ""

                    papers.append(metadata)

                    if len(papers) >= max_results:
                        break
                
                if len(papers) >= max_results:
                    break

            logger.info(f"Retrieved {len(papers)} papers from OpenAlex")

            df: pd.DataFrame = pd.DataFrame(papers)
            df.to_csv(INGESTED_DATA_CSV, index=False)
            logger.info(f"Saved ingested data to {INGESTED_DATA_CSV}")

            logger.info(f"Papers with abstracts: {df['abstract'].notna().sum()}")
            logger.info(f"Papers with OA URLs: {df['oa_url'].notna().sum()}")

            return df

        except Exception as e:
            logger.error(f"Error during ingestion: {e}", exc_info=True)
            raise

    def __setup_pyalex(self) -> None:
        """Configure pyalex with email for polite pool access."""
        if OPENALEX_EMAIL:
            pyalex_config.email = OPENALEX_EMAIL
            logger.info(f"PyAlex configured with email: {OPENALEX_EMAIL}")

    def __extract_paper_metadata(self, work: Dict[str, Any]) -> Dict[str, Any]:
        """
        Extract relevant metadata from an OpenAlex work object.

        Args:
            work: OpenAlex work dictionary

        Returns:
            Dictionary with extracted metadata
        """
        oa_url: Optional[str] = None
        if work.get("open_access") and work["open_access"].get("oa_url"):
            oa_url = work["open_access"]["oa_url"]
        
        for location in work.get("locations", []):
            if "arxiv" in (location.get("landing_page_url") or "").lower():
                landing: str = location.get("landing_page_url", "")
                oa_url = landing.replace("abs", "pdf") if "abs" in landing else oa_url
                break

        authors: List[str] = []
        if work.get("authorships"):
            authors = [
                authorship.get("author", {}).get("display_name", "Unknown")
                for authorship in work["authorships"]
            ]
        authors_str: str = "; ".join(authors) if authors else "Unknown"

        return {
            "title": work.get("title", "No title"),
            "abstract": work.get("abstract_inverted_index", None),
            "authors": authors_str,
            "year": work.get("publication_year"),
            "doi": work.get("doi"),
            "oa_url": oa_url,
            "openalex_id": work.get("id"),
            "cited_by_count": work.get("cited_by_count", 0),
        }

    def __reconstruct_abstract(self, inverted_index: Optional[Dict[str, List[int]]]) -> str:
        """
        Reconstruct abstract from OpenAlex inverted index format.

        Args:
            inverted_index: Dictionary mapping words to position lists

        Returns:
            Reconstructed abstract string
        """
        if not inverted_index:
            return ""

        word_positions: List[tuple[int, str]] = []
        for word, positions in inverted_index.items():
            for pos in positions:
                word_positions.append((pos, word))

        word_positions.sort(key=lambda x: x[0])
        return " ".join([word for _, word in word_positions])

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )

    ingestor = OpenAlexIngestor()
    df = ingestor.ingest_papers()
    print(f"\nIngested {len(df)} papers")
    print(f"\nFirst few rows:\n{df.head()}")
