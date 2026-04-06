"""Automated screening module using local LLM via Ollama."""

import logging
import time
from typing import Optional
import pandas as pd
from pydantic import BaseModel, Field
import ollama
from config import (
    OLLAMA_MODEL,
    SCREENING_TEMPERATURE,
    THERMAL_SLEEP_INTERVAL,
    SCREENED_DATA_CSV,
)

logger = logging.getLogger(__name__)


class ScreeningResult(BaseModel):
    """Pydantic schema for structured LLM screening output."""

    is_eligible: bool = Field(
        description="Whether the paper meets inclusion criteria"
    )
    rejection_reason: Optional[str] = Field(
        default=None,
        description="Reason for rejection if not eligible, null otherwise"
    )


SCREENING_PROMPT_TEMPLATE = """You are an expert reviewer conducting a systematic literature review on Conformalized Kolmogorov-Arnold Networks (KANs), Causal Inference, and Clinical Risk Prediction.

**Inclusion Criteria:**
- Paper discusses Kolmogorov-Arnold Networks (KANs) or related architectures
- Paper addresses conformal prediction OR causal inference methods
- Paper has applications or relevance to clinical settings, patient outcomes, ICU risk prediction, or healthcare

**Exclusion Criteria:**
- Pure theoretical mathematics with no ML/AI application
- No mention of KANs, conformal prediction, or causal inference
- Not related to clinical/healthcare domain

**Paper to Review:**

Title: {title}

Abstract: {abstract}

Based on the inclusion and exclusion criteria, determine if this paper is eligible for the systematic review. If rejected, provide a brief reason.
"""


def screen_paper(title: str, abstract: str) -> ScreeningResult:
    """
    Screen a single paper using LLM.

    Args:
        title: Paper title
        abstract: Paper abstract

    Returns:
        ScreeningResult with eligibility decision
    """
    if not abstract or len(abstract.strip()) < 50:
        logger.warning(f"Insufficient abstract for: {title[:50]}...")
        return ScreeningResult(
            is_eligible=False,
            rejection_reason="Insufficient or missing abstract"
        )

    prompt = SCREENING_PROMPT_TEMPLATE.format(
        title=title,
        abstract=abstract
    )

    try:
        response = ollama.chat(
            model=OLLAMA_MODEL,
            messages=[{"role": "user", "content": prompt}],
            format=ScreeningResult.model_json_schema(),
            options={
                "temperature": SCREENING_TEMPERATURE,
            }
        )

        # Parse structured output
        result = ScreeningResult.model_validate_json(
            response["message"]["content"]
        )

        return result

    except Exception as e:
        logger.error(f"Error screening paper '{title[:50]}...': {e}")
        return ScreeningResult(
            is_eligible=False,
            rejection_reason=f"Screening error: {str(e)}"
        )


def screen_papers(df: pd.DataFrame) -> pd.DataFrame:
    """
    Screen all papers in the DataFrame.

    Args:
        df: DataFrame with ingested papers

    Returns:
        DataFrame containing only eligible papers
    """
    logger.info(f"Starting screening of {len(df)} papers")

    results = []

    for idx, row in df.iterrows():
        logger.info(f"Screening paper {idx + 1}/{len(df)}: {row['title'][:60]}...")

        result = screen_paper(row["title"], row["abstract"])

        if result.is_eligible:
            logger.info(f"  ✓ ELIGIBLE")
            results.append({
                **row.to_dict(),
                "screening_eligible": True,
                "rejection_reason": None
            })
        else:
            logger.info(f"  ✗ REJECTED: {result.rejection_reason}")
            results.append({
                **row.to_dict(),
                "screening_eligible": False,
                "rejection_reason": result.rejection_reason
            })

        # Thermal management: sleep between requests
        if idx < len(df) - 1:
            time.sleep(THERMAL_SLEEP_INTERVAL)

    # Create DataFrame with all results
    results_df = pd.DataFrame(results)

    # Save complete results
    results_df.to_csv(SCREENED_DATA_CSV.parent / "screening_all_results.csv", index=False)
    logger.info(f"Saved all screening results to screening_all_results.csv")

    # Filter to eligible only
    eligible_df = results_df[results_df["screening_eligible"] == True].copy()

    # Save eligible papers
    eligible_df.to_csv(SCREENED_DATA_CSV, index=False)
    logger.info(f"Saved {len(eligible_df)} eligible papers to {SCREENED_DATA_CSV}")

    logger.info(f"\nScreening Summary:")
    logger.info(f"  Total papers: {len(df)}")
    logger.info(f"  Eligible: {len(eligible_df)}")
    logger.info(f"  Rejected: {len(df) - len(eligible_df)}")

    return eligible_df


if __name__ == "__main__":
    # Configure logging for standalone execution
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )

    from config import INGESTED_DATA_CSV

    # Load ingested data
    df = pd.read_csv(INGESTED_DATA_CSV)
    logger.info(f"Loaded {len(df)} ingested papers")

    # Screen papers
    eligible_df = screen_papers(df)
    print(f"\n{len(eligible_df)} papers passed screening")
