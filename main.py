"""
Main orchestrator for automated systematic literature review pipeline.

This pipeline performs:
1. Data ingestion from OpenAlex API
2. AI-based abstract screening using local LLM
3. PDF download for open access papers
4. Full-text extraction and structured data extraction
5. Generation of final reference matrix
"""

import logging
import sys
from pathlib import Path
import argparse
from datetime import datetime
from typing import Dict, Any
import pandas as pd

from ingestion import OpenAlexIngestor
from screening import LLMScreener
from downloader import PDFDownloader
from extraction import DataExtractor
from config import OUTPUT_DIR, OLLAMA_MODEL
from config_loader import ConfigLoader


class PipelineOrchestrator:
    """Orchestrates the steps of the auto-sysrev pipeline."""

    def run_pipeline(
        self,
        skip_ingestion: bool = False,
        skip_screening: bool = False,
        skip_download: bool = False,
        skip_extraction: bool = False
    ) -> bool:
        """
        Run the complete systematic review pipeline.

        Args:
            skip_ingestion: Skip ingestion step (use existing data)
            skip_screening: Skip screening step
            skip_download: Skip PDF download step
            skip_extraction: Skip extraction step
        """
        logger: logging.Logger = logging.getLogger(__name__)

        config_loader = ConfigLoader()
        config: Dict[str, Any] = config_loader.load_config()

        logger.info("=" * 80)
        logger.info("AUTOMATED SYSTEMATIC LITERATURE REVIEW PIPELINE")
        logger.info("=" * 80)
        logger.info(f"Project: {config.get('project_name', 'My SLR Project')}")
        logger.info(f"Target Query: {config.get('openalex_query')}")
        logger.info(f"Max papers to ingest: {config.get('max_papers', 200)}")
        logger.info(f"LLM Model: {OLLAMA_MODEL}")
        logger.info("=" * 80)

        if not (skip_screening and skip_extraction):
            if not self.__check_ollama_connection():
                logger.error("Ollama is not properly configured. Exiting.")
                return False

        try:
            # Step 1: Data Ingestion
            if not skip_ingestion:
                logger.info("\n" + "=" * 80)
                logger.info("STEP 1: DATA INGESTION")
                logger.info("=" * 80)
                ingestor = OpenAlexIngestor()
                df_ingested: pd.DataFrame = ingestor.ingest_papers()
                logger.info(f"✓ Ingested {len(df_ingested)} papers")
            else:
                logger.info("\n" + "=" * 80)
                logger.info("STEP 1: DATA INGESTION (SKIPPED)")
                logger.info("=" * 80)
                from config import INGESTED_DATA_CSV
                df_ingested = pd.read_csv(INGESTED_DATA_CSV)
                logger.info(f"Loaded {len(df_ingested)} papers from {INGESTED_DATA_CSV}")

            # Step 2: Automated Screening
            if not skip_screening:
                logger.info("\n" + "=" * 80)
                logger.info("STEP 2: AUTOMATED SCREENING")
                logger.info("=" * 80)
                screener = LLMScreener()
                df_screened: pd.DataFrame = screener.screen_papers(df_ingested)
                logger.info(f"✓ {len(df_screened)} papers passed screening")
            else:
                logger.info("\n" + "=" * 80)
                logger.info("STEP 2: AUTOMATED SCREENING (SKIPPED)")
                logger.info("=" * 80)
                from config import SCREENED_DATA_CSV
                df_screened = pd.read_csv(SCREENED_DATA_CSV)
                logger.info(f"Loaded {len(df_screened)} screened papers")

            # Step 3: PDF Download
            if not skip_download:
                logger.info("\n" + "=" * 80)
                logger.info("STEP 3: PDF DOWNLOAD")
                logger.info("=" * 80)
                downloader = PDFDownloader()
                df_with_pdfs: pd.DataFrame = downloader.download_papers(df_screened)
                logger.info(f"✓ Downloaded {df_with_pdfs['pdf_downloaded'].sum()} PDFs")

                from config import SCREENED_DATA_CSV
                df_with_pdfs.to_csv(SCREENED_DATA_CSV, index=False)
            else:
                logger.info("\n" + "=" * 80)
                logger.info("STEP 3: PDF DOWNLOAD (SKIPPED)")
                logger.info("=" * 80)
                df_with_pdfs = df_screened

            # Step 4: Full-Text Extraction
            if not skip_extraction:
                logger.info("\n" + "=" * 80)
                logger.info("STEP 4: FULL-TEXT EXTRACTION")
                logger.info("=" * 80)
                extractor = DataExtractor()
                df_extracted: pd.DataFrame = extractor.extract_all_papers(df_with_pdfs)
                logger.info(f"✓ Extracted data from {df_extracted['extraction_successful'].sum()} papers")

                logger.info("\n" + "=" * 80)
                logger.info("GENERATING FINAL REFERENCE MATRIX")
                logger.info("=" * 80)
                extractor.generate_final_matrix(df_extracted)
            else:
                logger.info("\n" + "=" * 80)
                logger.info("STEP 4: FULL-TEXT EXTRACTION (SKIPPED)")
                logger.info("=" * 80)

            logger.info("\n" + "=" * 80)
            logger.info("PIPELINE COMPLETED SUCCESSFULLY")
            logger.info("=" * 80)
            logger.info(f"Output directory: {OUTPUT_DIR}")

            return True

        except KeyboardInterrupt:
            logger.warning("\n\nPipeline interrupted by user")
            return False

        except Exception as e:
            logger.error(f"\n\nPipeline failed with error: {e}", exc_info=True)
            return False

    def setup_logging(self, log_level: str = "INFO") -> logging.Logger:
        """
        Configure logging for the pipeline.
        This provides the global logger before running the pipeline.
        """
        log_file: Path = OUTPUT_DIR / f"pipeline_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

        logging.basicConfig(
            level=getattr(logging, log_level.upper()),
            format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler(sys.stdout)
            ],
            force=True
        )

        logger: logging.Logger = logging.getLogger(__name__)
        logger.info(f"Log file: {log_file}")

        return logger

    def __check_ollama_connection(self) -> bool:
        """Check if Ollama is running and model is available."""
        logger: logging.Logger = logging.getLogger(__name__)

        try:
            import ollama

            response: Any = ollama.list()
            
            model_names: list[str] = []
            models_list: Any = response.get('models', []) if isinstance(response, dict) else response.models
            
            for m in models_list:
                if isinstance(m, dict):
                    name: str = m.get('model') or m.get('name', '')
                else:
                    name: str = getattr(m, 'model', getattr(m, 'name', ''))
                
                if name:
                    model_names.append(name)

            logger.info(f"Ollama is running. Available models: {', '.join(model_names)}")

            target: str = OLLAMA_MODEL
            if target not in model_names and f"{target}:latest" in model_names:
                target = f"{target}:latest"
                logger.info(f"Using '{target}' as a match for '{OLLAMA_MODEL}'")

            if target not in model_names:
                logger.warning(f"Target model '{OLLAMA_MODEL}' not found. Available: {', '.join(model_names)}")
                logger.warning(f"  Run: ollama pull {OLLAMA_MODEL}")
                return False

            logger.info(f"✓ Target model '{target}' is available")
            return True

        except Exception as e:
            logger.error(f"Cannot connect to Ollama: {e}")
            logger.error("Please ensure Ollama is running: https://ollama.ai")
            return False


def main() -> None:
    """Main entry point with CLI argument parsing."""
    parser: argparse.ArgumentParser = argparse.ArgumentParser(
        description="Automated Systematic Literature Review Pipeline"
    )

    parser.add_argument(
        "--skip-ingestion",
        action="store_true",
        help="Skip ingestion step and use existing data"
    )

    parser.add_argument(
        "--skip-screening",
        action="store_true",
        help="Skip screening step"
    )

    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip PDF download step"
    )

    parser.add_argument(
        "--skip-extraction",
        action="store_true",
        help="Skip extraction step"
    )

    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level (default: INFO)"
    )

    args: argparse.Namespace = parser.parse_args()

    orchestrator = PipelineOrchestrator()
    orchestrator.setup_logging(args.log_level)

    success: bool = orchestrator.run_pipeline(
        skip_ingestion=args.skip_ingestion,
        skip_screening=args.skip_screening,
        skip_download=args.skip_download,
        skip_extraction=args.skip_extraction
    )

    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()