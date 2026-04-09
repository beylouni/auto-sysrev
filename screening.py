"""Automated screening module using local LLM via Ollama."""
import time
import gc
import os
from pathlib import Path
import logging
from typing import Optional, Dict, Any, List
import pandas as pd
from pydantic import BaseModel, Field
import ollama
from config import (
    OLLAMA_MODEL,
    SCREENING_TEMPERATURE,
    THERMAL_SLEEP_INTERVAL,
    SCREENED_DATA_CSV,
)
from config_loader import ConfigLoader

logger = logging.getLogger(__name__)

class ScreeningResult(BaseModel):
    """Esquema Pydantic para saída estruturada com flag de revisão manual."""
    is_eligible: bool = Field(
        description="Indica se o artigo atende aos critérios de inclusão."
    )
    requires_manual_review: bool = Field(
        default=False,
        description="Indica se o avaliador humano deve revisar este artigo devido a ambiguidade ou potencial relevância metodológica oculta."
    )
    rejection_reason: Optional[str] = Field(
        default=None,
        description="Razão para rejeição ou motivo da dúvida para revisão manual."
    )


class LLMScreener:
    """Orchestrates paper screening via LLM against dynamically loaded configuration criteria."""

    SCREENING_USER_TEMPLATE: str = (
        "Paper Title: {title}\n\n"
        "Paper Abstract: {abstract}\n"
    )

    def screen_papers(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Screen all papers with memory optimization and on-the-fly disk writing.
        """
        logger.info(f"Starting screening of {len(df)} papers (Optimized Mode)")

        config_loader = ConfigLoader()
        config: Dict[str, Any] = config_loader.load_config()
        raw_prompt: str = config.get("screening_prompt", "")
        system_prompt: str = raw_prompt.replace("{criteria}", config.get("screening_criteria", ""))

        csv_path: Path = SCREENED_DATA_CSV.parent / "screening_all_results.csv"
        
        records: List[Dict[str, Any]] = df.to_dict('records')
        eligible_records: List[Dict[str, Any]] = []

        if os.path.exists(csv_path):
            os.remove(csv_path)

        for idx, row in enumerate(records):
            logger.info(f"Screening paper {idx + 1}/{len(records)}: {str(row.get('title', ''))[:60]}...")

            result: ScreeningResult = self.__screen_paper(
                str(row.get("title", "")), 
                str(row.get("abstract", "")), 
                system_prompt
            )

            row["screening_eligible"] = result.is_eligible
            row["manual_review"] = getattr(result, 'requires_manual_review', False)
            row["rejection_reason"] = result.rejection_reason

            if result.requires_manual_review:
                logger.info(f"  ⚠ MANUAL REVIEW REQUIRED: {result.rejection_reason}")
                eligible_records.append(row)
            elif result.is_eligible:
                logger.info(f"  ✓ ELIGIBLE")
                eligible_records.append(row)
            else:
                logger.info(f"  ✗ REJECTED: {result.rejection_reason}")

            mode: str = 'a' if idx > 0 else 'w'
            pd.DataFrame([row]).to_csv(csv_path, mode=mode, header=(mode == 'w'), index=False)

            del result
            if idx % 5 == 0:
                gc.collect()

            if idx < len(records) - 1:
                time.sleep(THERMAL_SLEEP_INTERVAL)

        logger.info(f"Saved all {len(records)} screening results to {csv_path.name}")

        eligible_df: pd.DataFrame = pd.DataFrame(eligible_records)
        if not eligible_df.empty:
            eligible_df.to_csv(SCREENED_DATA_CSV, index=False)
            logger.info(f"Saved {len(eligible_df)} eligible papers to {SCREENED_DATA_CSV.name}")
        else:
            logger.warning("No papers passed the screening.")

        logger.info(f"\nScreening Summary:")
        logger.info(f"  Total papers: {len(records)}")
        logger.info(f"  Eligible/Manual Review: {len(eligible_df)}")
        logger.info(f"  Rejected: {len(records) - len(eligible_df)}")

        return eligible_df

    def __screen_paper(self, title: str, abstract: str, system_prompt: str) -> ScreeningResult:
        """
        Screen paper using System Prompt + User Prompt.
        """
        if not abstract or len(abstract.strip()) < 50:
            logger.warning(f"Insufficient abstract for: {title[:50]}...")
            return ScreeningResult(
                is_eligible=False, 
                rejection_reason="Insufficient abstract"
            )

        context_abstract: str = abstract

        try:
            gemma4_options: Dict[str, Any] = {
                "temperature": 1.0, 
                "top_p": 0.95,
                "top_k": 64
            }

            response: Any = ollama.chat(
                model=OLLAMA_MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": self.SCREENING_USER_TEMPLATE.format(title=title, abstract=context_abstract)}
                ],
                format=ScreeningResult.model_json_schema(),
                options=gemma4_options
            )
            
            content = response["message"]["content"]
            if isinstance(content, str):
                 return ScreeningResult.model_validate_json(content)
            else:
                 return ScreeningResult(is_eligible=False, rejection_reason="LLM response invalid")
            
        except Exception as e:
            logger.error(f"Error screening paper '{title[:50]}...': {e}")
            return ScreeningResult(is_eligible=False, rejection_reason=f"Screening error: {str(e)}")

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )

    from config import INGESTED_DATA_CSV

    df = pd.read_csv(INGESTED_DATA_CSV)
    logger.info(f"Loaded {len(df)} ingested papers")

    screener = LLMScreener()
    eligible_df = screener.screen_papers(df)
    print(f"\n{len(eligible_df)} papers passed screening")
