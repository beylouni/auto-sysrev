"""Data ingestion module using OpenAlex API."""

import logging
from typing import Optional
import pandas as pd
from pyalex import Works, config as pyalex_config
from config import OPENALEX_QUERY, OPENALEX_SEMANTIC_QUERY, OPENALEX_EMAIL, INGESTED_DATA_CSV

logger = logging.getLogger(__name__)

def setup_pyalex():
    """Configure pyalex with email for polite pool access."""
    if OPENALEX_EMAIL:
        pyalex_config.email = OPENALEX_EMAIL
        logger.info(f"PyAlex configured with email: {OPENALEX_EMAIL}")


def extract_paper_metadata(work: dict) -> dict:
    """
    Extract relevant metadata from an OpenAlex work object.

    Args:
        work: OpenAlex work dictionary

    Returns:
        Dictionary with extracted metadata
    """
    # Extract open access URL
    # Procure onde ele define o oa_url e substitua por isso:
    oa_url = None
    if work.get("open_access") and work["open_access"].get("oa_url"):
        oa_url = work["open_access"]["oa_url"]
    
    # Se houver um link de localização que seja do arXiv, use ele!
    for location in work.get("locations", []):
        if "arxiv" in (location.get("landing_page_url") or "").lower():
            # Tenta construir o link direto do PDF do arXiv
            landing = location.get("landing_page_url")
            oa_url = landing.replace("abs", "pdf") if "abs" in landing else oa_url
            break

    # Extract authors
    authors = []
    if work.get("authorships"):
        authors = [
            authorship.get("author", {}).get("display_name", "Unknown")
            for authorship in work["authorships"]
        ]
    authors_str = "; ".join(authors) if authors else "Unknown"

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


def reconstruct_abstract(inverted_index: Optional[dict]) -> str:
    """
    Reconstruct abstract from OpenAlex inverted index format.

    Args:
        inverted_index: Dictionary mapping words to position lists

    Returns:
        Reconstructed abstract string
    """
    if not inverted_index:
        return ""

    # Create a list of (position, word) tuples
    word_positions = []
    for word, positions in inverted_index.items():
        for pos in positions:
            word_positions.append((pos, word))

    # Sort by position and join
    word_positions.sort(key=lambda x: x[0])
    return " ".join([word for _, word in word_positions])


def ingest_papers(max_results: int = 200) -> pd.DataFrame:
    """
    Query OpenAlex API and retrieve paper metadata.

    Args:
        max_results: Maximum number of papers to retrieve

    Returns:
        DataFrame containing paper metadata
    """
    setup_pyalex()

    try:
        if OPENALEX_SEMANTIC_QUERY:
            logger.info(f"Querying OpenAlex SEMANTICALLY with: {OPENALEX_SEMANTIC_QUERY}")
            pager = Works().similar(OPENALEX_SEMANTIC_QUERY).paginate(method="page", per_page=50)
        else:
            logger.info(f"Querying OpenAlex with BOOLEAN: {OPENALEX_QUERY}")
            pager = Works().search(OPENALEX_QUERY).paginate(per_page=200)
        
        papers = []
        for page in pager:
            for work in page:
                metadata = extract_paper_metadata(work)

                # Reconstruct abstract from inverted index
                if metadata["abstract"]:
                    metadata["abstract"] = reconstruct_abstract(metadata["abstract"])
                else:
                    metadata["abstract"] = ""

                papers.append(metadata)

                # Para se atingiu o limite solicitado
                if len(papers) >= max_results:
                    break
            
            # Quebra o loop externo das páginas também
            if len(papers) >= max_results:
                break

        logger.info(f"Retrieved {len(papers)} papers from OpenAlex")

        # Create DataFrame
        df = pd.DataFrame(papers)

        # Save to CSV
        df.to_csv(INGESTED_DATA_CSV, index=False)
        logger.info(f"Saved ingested data to {INGESTED_DATA_CSV}")

        # Log statistics
        logger.info(f"Papers with abstracts: {df['abstract'].notna().sum()}")
        logger.info(f"Papers with OA URLs: {df['oa_url'].notna().sum()}")

        return df

    except Exception as e:
        logger.error(f"Error during ingestion: {e}", exc_info=True)
        raise


if __name__ == "__main__":
    # Configure logging for standalone execution
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )

    df = ingest_papers()
    print(f"\nIngested {len(df)} papers")
    print(f"\nFirst few rows:\n{df.head()}")
