"""
Main orchestrator for automated systematic literature review pipeline.

This pipeline performs:
1. Data ingestion from OpenAlex API
2. AI-based abstract screening using local LLM
3. PDF download for open access papers
4. Full-text extraction and structured data extraction
5. Generation of final reference matrix
6. Export of LaTeX tables for thesis
"""

import logging
import sys
from pathlib import Path
import argparse
from datetime import datetime

# Import pipeline modules
import ingestion
import screening
import downloader
import extraction
from config import OUTPUT_DIR, OLLAMA_MODEL


def setup_logging(log_level: str = "INFO"):
    """
    Configure logging for the pipeline.

    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR)
    """
    log_file = OUTPUT_DIR / f"pipeline_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(sys.stdout)
        ]
    )

    logger = logging.getLogger(__name__)
    logger.info(f"Log file: {log_file}")

    return logger


def check_ollama_connection():
    """Check if Ollama is running and model is available."""
    logger = logging.getLogger(__name__)

    try:
        import ollama

        # Tenta listar os modelos
        response = ollama.list()
        
        # Lida com a mudança de 'name' para 'model' nas versões da biblioteca
        model_names = []
        # Verifica se 'models' está na resposta (pode ser dict ou objeto)
        models_list = response.get('models', []) if isinstance(response, dict) else response.models
        
        for m in models_list:
            if isinstance(m, dict):
                # Tenta pegar 'model', se não existir tenta 'name'
                name = m.get('model') or m.get('name')
            else:
                # Caso a biblioteca retorne objetos em vez de dicionários
                name = getattr(m, 'model', getattr(m, 'name', None))
            
            if name:
                model_names.append(name)

        logger.info(f"Ollama is running. Available models: {', '.join(model_names)}")

        # Verifica se o modelo exato está presente ou se precisa remover o ':latest'
        target = OLLAMA_MODEL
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


def run_pipeline(
    max_papers: int = 200,
    skip_ingestion: bool = False,
    skip_screening: bool = False,
    skip_download: bool = False,
    skip_extraction: bool = False
):
    """
    Run the complete systematic review pipeline.

    Args:
        max_papers: Maximum papers to ingest from OpenAlex
        skip_ingestion: Skip ingestion step (use existing data)
        skip_screening: Skip screening step
        skip_download: Skip PDF download step
        skip_extraction: Skip extraction step
    """
    logger = logging.getLogger(__name__)

    logger.info("=" * 80)
    logger.info("AUTOMATED SYSTEMATIC LITERATURE REVIEW PIPELINE")
    logger.info("=" * 80)
    logger.info(f"Target: Conformalized KANs, Causal Inference, Clinical Risk Prediction")
    logger.info(f"Max papers to ingest: {max_papers}")
    logger.info(f"LLM Model: {OLLAMA_MODEL}")
    logger.info("=" * 80)

    # Check Ollama connection before proceeding
    if not (skip_screening and skip_extraction):
        if not check_ollama_connection():
            logger.error("Ollama is not properly configured. Exiting.")
            return False

    try:
        # Step 1: Data Ingestion
        if not skip_ingestion:
            logger.info("\n" + "=" * 80)
            logger.info("STEP 1: DATA INGESTION")
            logger.info("=" * 80)
            df_ingested = ingestion.ingest_papers(max_results=max_papers)
            logger.info(f"✓ Ingested {len(df_ingested)} papers")
        else:
            logger.info("\n" + "=" * 80)
            logger.info("STEP 1: DATA INGESTION (SKIPPED)")
            logger.info("=" * 80)
            import pandas as pd
            from config import INGESTED_DATA_CSV
            df_ingested = pd.read_csv(INGESTED_DATA_CSV)
            logger.info(f"Loaded {len(df_ingested)} papers from {INGESTED_DATA_CSV}")

        # Step 2: Automated Screening
        if not skip_screening:
            logger.info("\n" + "=" * 80)
            logger.info("STEP 2: AUTOMATED SCREENING")
            logger.info("=" * 80)
            df_screened = screening.screen_papers(df_ingested)
            logger.info(f"✓ {len(df_screened)} papers passed screening")
        else:
            logger.info("\n" + "=" * 80)
            logger.info("STEP 2: AUTOMATED SCREENING (SKIPPED)")
            logger.info("=" * 80)
            import pandas as pd
            from config import SCREENED_DATA_CSV
            df_screened = pd.read_csv(SCREENED_DATA_CSV)
            logger.info(f"Loaded {len(df_screened)} screened papers")

        # Step 3: PDF Download
        if not skip_download:
            logger.info("\n" + "=" * 80)
            logger.info("STEP 3: PDF DOWNLOAD")
            logger.info("=" * 80)
            df_with_pdfs = downloader.download_papers(df_screened)
            logger.info(f"✓ Downloaded {df_with_pdfs['pdf_downloaded'].sum()} PDFs")

            # Update screened data CSV with download status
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
            df_extracted = extraction.extract_all_papers(df_with_pdfs)
            logger.info(f"✓ Extracted data from {df_extracted['extraction_successful'].sum()} papers")

            # Generate final matrix
            logger.info("\n" + "=" * 80)
            logger.info("GENERATING FINAL REFERENCE MATRIX")
            logger.info("=" * 80)
            extraction.generate_final_matrix(df_extracted)
        else:
            logger.info("\n" + "=" * 80)
            logger.info("STEP 4: FULL-TEXT EXTRACTION (SKIPPED)")
            logger.info("=" * 80)

        # Step 5: LaTeX Export
        logger.info("\n" + "=" * 80)
        logger.info("STEP 5: EXPORTING LATEX TABLES")
        logger.info("=" * 80)
        try:
            import latex_exporter
            latex_exporter.generate_thesis_tables()
        except ImportError:
            logger.warning("Módulo latex_exporter.py não encontrado. Pulei a geração das tabelas.")
        except Exception as e:
            logger.error(f"Erro ao gerar as tabelas LaTeX: {e}")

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


def main():
    """Main entry point with CLI argument parsing."""
    parser = argparse.ArgumentParser(
        description="Automated Systematic Literature Review Pipeline"
    )

    parser.add_argument(
        "--max-papers",
        type=int,
        default=200,
        help="Maximum number of papers to ingest (default: 200)"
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

    args = parser.parse_args()

    # Setup logging
    setup_logging(args.log_level)

    # Run pipeline
    success = run_pipeline(
        max_papers=args.max_papers,
        skip_ingestion=args.skip_ingestion,
        skip_screening=args.skip_screening,
        skip_download=args.skip_download,
        skip_extraction=args.skip_extraction
    )

    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()