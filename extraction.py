import logging
import re
import time
from pathlib import Path
from typing import Optional, Dict, Any, List, Type
import pandas as pd
from pydantic import BaseModel, Field, create_model
import fitz  # PyMuPDF
import ollama
import json
from config import (
    OLLAMA_MODEL,
    EXTRACTION_CONTEXT_WINDOW,
    EXTRACTION_TEMPERATURE,
    THERMAL_SLEEP_INTERVAL,
    FINAL_MATRIX_CSV,
    FINAL_MATRIX_EXCEL,
)
from config_loader import ConfigLoader

logger = logging.getLogger(__name__)

class DataExtractor:
    """Handles parsing and extracting structured information from paper PDFs."""

    def extract_all_papers(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Extract information from all papers with downloaded PDFs.
        """
        logger.info(f"Starting extraction for papers with PDFs")
        
        config_loader = ConfigLoader()
        config: Dict[str, Any] = config_loader.load_config()
        extraction_fields_config: List[Dict[str, Any]] = config.get("extraction_fields", [])
        prompt_template: str = config.get("extraction_prompt", "")
        instructions: str = config.get("extraction_instructions", "")

        if not extraction_fields_config:
            logger.error("No extraction fields found in configuration!")
            df["extraction_successful"] = False
            return df

        DynamicModel: Type[BaseModel] = self.__get_dynamic_extraction_model(extraction_fields_config)
        field_names: List[str] = [field["name"] for field in extraction_fields_config]

        df_with_pdfs: pd.DataFrame = df[df["pdf_downloaded"] == True].copy()
        
        if df_with_pdfs.empty:
            logger.warning("No PDFs available for extraction. Skipping LLM processing.")
            df["extraction_successful"] = False
            for col in field_names:
                if col not in df.columns:
                    df[col] = pd.NA
            return df

        logger.info(f"Papers with PDFs: {len(df_with_pdfs)}")

        results: List[Dict[str, Any]] = []
        records: List[Dict[str, Any]] = df_with_pdfs.to_dict('records')

        for idx, row in enumerate(records):
            logger.info(f"Extracting paper {idx + 1}/{len(records)}: {str(row.get('title', ''))[:60]}...")

            pdf_path: Path = Path(str(row["pdf_path"]))
            if not pdf_path.exists():
                logger.warning(f"  ✗ PDF file not found: {pdf_path}")
                row["extraction_successful"] = False
                results.append(row)
                continue

            result: Optional[BaseModel] = self.__extract_from_paper(
                pdf_path, DynamicModel, prompt_template, instructions
            )

            if result:
                logger.info("  ✓ Extraction successful")
                extracted_data: Dict[str, Any] = {"extraction_successful": True}
                for field_name in field_names:
                    extracted_data[field_name] = getattr(result, field_name, "Not mentioned")
                row.update(extracted_data)
            else:
                logger.error("  ✗ Extraction failed")
                row["extraction_successful"] = False

            results.append(row)

            if idx < len(records) - 1:
                time.sleep(THERMAL_SLEEP_INTERVAL)

        extracted_df: pd.DataFrame = pd.DataFrame(results)
        
        merge_cols: List[str] = ['doi', 'extraction_successful'] + field_names
        df_merged: pd.DataFrame = pd.merge(
            df, 
            extracted_df[merge_cols], 
            on="doi", 
            how="left"
        )

        df_merged["extraction_successful"] = df_merged["extraction_successful"].fillna(False)

        logger.info(f"\nExtraction Summary:")
        logger.info(f"  Total eligible papers: {len(df)}")
        logger.info(f"  Papers with PDFs: {len(df_with_pdfs)}")
        logger.info(f"  Successful extractions: {df_merged['extraction_successful'].sum()}")

        return df_merged

    def generate_final_matrix(self, df: pd.DataFrame) -> None:
        """
        Generate final reference matrix and export to CSV/Excel.
        """
        logger.info("Generating final reference matrix")
        
        config_loader = ConfigLoader()
        config: Dict[str, Any] = config_loader.load_config()
        extraction_fields_config: List[Dict[str, Any]] = config.get("extraction_fields", [])
        field_names: List[str] = [field["name"] for field in extraction_fields_config]

        matrix_columns: List[str] = [
            "title",
            "authors",
            "year",
            "doi"
        ] + field_names + [
            "cited_by_count"
        ]

        final_df: pd.DataFrame = df[df["extraction_successful"] == True][matrix_columns].copy()

        final_df = final_df.drop_duplicates(subset=['title'], keep='first')

        final_df.to_csv(FINAL_MATRIX_CSV, index=False)
        logger.info(f"Saved final deduplicated matrix to {FINAL_MATRIX_CSV.name}")

        final_df = final_df.replace(r'[\x00-\x08\x0b-\x0c\x0e-\x1f]', '', regex=True)

        final_df.to_excel(FINAL_MATRIX_EXCEL, index=False, engine="openpyxl")
        logger.info(f"Saved final deduplicated matrix to {FINAL_MATRIX_EXCEL.name}")

        logger.info(f"\nFinal matrix contains {len(final_df)} unique papers")


    def __get_dynamic_extraction_model(self, fields_config: List[Dict[str, Any]]) -> Type[BaseModel]:
        """Creates a Pydantic model dynamically based on configuration."""
        field_definitions: Dict[str, Any] = {}
        for field in fields_config:
            field_definitions[field["name"]] = (str, Field(description=field["description"]))
        return create_model('DynamicExtractionResult', **field_definitions)


    def __extract_text_from_pdf(self, pdf_path: Path) -> Optional[str]:
        """
        Extract text from the first 12 pages of the PDF to save memory.
        """
        try:
            doc: fitz.Document = fitz.open(pdf_path)

            text_parts: List[str] = []
            max_pages: int = min(len(doc), 12) 
            
            for page_num in range(max_pages):
                page: fitz.Page = doc[page_num]
                text_parts.append(page.get_text())

            full_text: str = "\n".join(text_parts)
            total_pages: int = len(doc)
            doc.close()

            logger.info(f"  Extracted {len(full_text)} characters from the first {max_pages} pages (out of {total_pages})")
            return full_text

        except Exception as e:
            logger.error(f"  Error extracting text from PDF: {e}")
            return None


    def __extract_from_paper(self, pdf_path: Path, DynamicModel: Type[BaseModel], prompt_template: str, instructions: str) -> Optional[BaseModel]:
        """
        Extract structured information from paper PDF.
        """
        full_text: Optional[str] = self.__extract_text_from_pdf(pdf_path)
        if not full_text:
            return None

        max_chars: int = EXTRACTION_CONTEXT_WINDOW * 4 
        if len(full_text) > max_chars:
            logger.warning(f"  Text too long ({len(full_text)} chars), truncating to {max_chars}")
            full_text = full_text[:max_chars]

        prompt: str = prompt_template.replace("{full_text}", full_text).replace("{instructions}", instructions)

        try:
            response: Any = ollama.chat(
                model=OLLAMA_MODEL,
                messages=[{"role": "user", "content": prompt}],
                format=DynamicModel.model_json_schema(),
                options={
                    "temperature": EXTRACTION_TEMPERATURE,
                    "num_ctx": EXTRACTION_CONTEXT_WINDOW,
                }
            )

            raw_content: str = str(response["message"]["content"])
            json_match: Optional[re.Match] = re.search(r'\{.*\}', raw_content, re.DOTALL)
            clean_json_str: str = json_match.group(0) if json_match else raw_content

            try:
                return DynamicModel.model_validate_json(clean_json_str)
            except Exception as strict_error:
                logger.debug(f"Strict validation failed, attempting loose parsing. Error: {strict_error}")
                data: Dict[str, Any] = json.loads(clean_json_str)
                loose_data: Dict[str, Any] = {}
                for field_name in DynamicModel.model_fields.keys():
                    loose_data[field_name] = str(data.get(field_name, "Not mentioned"))
                return DynamicModel(**loose_data)

        except Exception as e:
            logger.error(f"  Error during LLM extraction: {e}", exc_info=True)
            return None

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    from config import SCREENED_DATA_CSV
    
    if SCREENED_DATA_CSV.exists():
        df = pd.read_csv(SCREENED_DATA_CSV)
        logger.info(f"Loaded {len(df)} screened papers")
        
        extractor = DataExtractor()
        df_with_extraction = extractor.extract_all_papers(df)
        extractor.generate_final_matrix(df_with_extraction)
        
        df_with_extraction.to_csv(SCREENED_DATA_CSV.parent / "complete_pipeline_results.csv", index=False)
        logger.info("Saved complete pipeline results")
    else:
        logger.error("Screened data CSV not found.")