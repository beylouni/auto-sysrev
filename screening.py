"""Automated screening module using local LLM via Ollama."""
import time
import gc
import os
from pathlib import Path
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


SCREENING_SYSTEM_PROMPT = """<|think|>
You are a highly specialized reviewer for a Systematic Literature Review. 
Your task is to identify relevant papers for a thesis that explores Trustworthy AI through three pillars: Interpretability, Uncertainty Quantification (Conformal Prediction), and Causal Inference.

**CRITICAL RULE:** For a paper to be ELIGIBLE, it must fall into one of these TWO tracks:

**TRACK 1: The Applied Track (Clinical + Advanced Methods)**
- DOMAIN: Healthcare, clinical risk, patient outcomes, ICU, mortality, etc.
- AND METHOD: Explicitly uses or discusses Inherent Interpretability (Glass-box models), Post-hoc Explainability (SHAP/LIME), Kolmogorov-Arnold Networks (KANs), Conformal Prediction, OR Causal Inference.

**TRACK 2: The Foundational Track (Pure Methodology)**
- If a paper proposes, evaluates, or advances any of the core methodologies: "Kolmogorov-Arnold Networks" (KANs), "Conformal Prediction", "Causal Inference", OR the theoretical debate of "Inherent Interpretability/Glass-box vs Post-hoc Explainability" (e.g., why not to use black boxes for high-stakes decisions), it is ELIGIBLE. These are foundational methods required for the methodological review.

**HARD EXCLUSION CRITERIA (Reject if any apply):**
- Papers about clinical risk that use standard ML (Random Forest, XGBoost, CNNs) WITHOUT ANY focus on interpretability, fairness, UQ, or causal inference.
- Purely medical/epidemiological papers with no machine learning methodological focus.

**MANUAL REVIEW CRITERIA:**
Set 'requires_manual_review' to true if:
- The paper introduces a highly novel mathematical variation of KANs or Conformal Prediction not yet applied to healthcare but with clear potential.
- The abstract is partially ambiguous regarding the 'clinical' application but the methodology is state-of-the-art.
- There is a conflict between a high-quality methodology and a non-standard dataset.

**DECISION LOGIC:**
- If Track 1 is met -> ELIGIBLE.
- If Track 2 is met -> ELIGIBLE.
- Otherwise -> REJECTED.

Provide your decision in the required JSON format. If REJECTED, specify exactly why it failed both tracks in the rejection_reason.
"""

SCREENING_USER_TEMPLATE = """
Paper Title: {title}

Paper Abstract: {abstract}
"""

def screen_paper(title: str, abstract: str) -> ScreeningResult:
    """
    Screen paper using System Prompt (with Thinking Mode) + User Prompt.
    """
    # NOVO: Adicionado termos de interpretabilidade e fairness da sua Tese
    high_priority_terms = [
        "kan", "kolmogorov-arnold", "conformalized", "conformal prediction", 
        "causal inference", "interpretable", "explainable", "black box", "fairness", "tmle"
    ]
    title_lower = title.lower()
    
    has_high_priority = any(term in title_lower for term in high_priority_terms)
    
    if (not abstract or len(abstract.strip()) < 50) and not has_high_priority:
        logger.warning(f"Insufficient abstract for: {title[:50]}...")
        return ScreeningResult(
            is_eligible=False, 
            rejection_reason="Insufficient abstract and title keywords not strong enough"
        )

    context_abstract = abstract if (abstract and len(abstract.strip()) > 50) else "[Abstract missing from metadata - evaluate based on Title keywords]"

    try:
        # Padrão ouro de amostragem recomendado pela Google DeepMind para o Gemma 4
        gemma4_options = {
            "temperature": 1.0, 
            "top_p": 0.95,
            "top_k": 64
        }

        response = ollama.chat(
            model=OLLAMA_MODEL,
            messages=[
                {"role": "system", "content": SCREENING_SYSTEM_PROMPT},
                {"role": "user", "content": SCREENING_USER_TEMPLATE.format(title=title, abstract=context_abstract)}
            ],
            format=ScreeningResult.model_json_schema(),
            options=gemma4_options
        )
        
        return ScreeningResult.model_validate_json(response["message"]["content"])
        
    except Exception as e:
        if has_high_priority:
            return ScreeningResult(is_eligible=True, rejection_reason=None)
        
        logger.error(f"Error screening paper '{title[:50]}...': {e}")
        return ScreeningResult(is_eligible=False, rejection_reason=f"Screening error: {str(e)}")



def screen_papers(df: pd.DataFrame) -> pd.DataFrame:
    """
    Screen all papers with memory optimization and on-the-fly disk writing.
    """
    logger.info(f"Starting screening of {len(df)} papers (Optimized Mode)")

    csv_path = SCREENED_DATA_CSV.parent / "screening_all_results.csv"
    
    # Converter o DataFrame para uma lista de dicionários (Muito mais leve que df.iterrows)
    records = df.to_dict('records')
    eligible_records = []

    # Se o arquivo já existe (de uma execução que caiu), limpa ele para começar de novo
    if os.path.exists(csv_path):
        os.remove(csv_path)

    for idx, row in enumerate(records):
        logger.info(f"Screening paper {idx + 1}/{len(records)}: {row['title'][:60]}...")

        result = screen_paper(row["title"], row["abstract"])

        # Atualiza a linha com o resultado
        row["screening_eligible"] = result.is_eligible
        row["manual_review"] = getattr(result, 'requires_manual_review', False)
        row["rejection_reason"] = result.rejection_reason

        # Lógica de log e armazenamento das aprovações
        if result.requires_manual_review:
            logger.info(f"  ⚠ MANUAL REVIEW REQUIRED: {result.rejection_reason}")
            eligible_records.append(row)
        elif result.is_eligible:
            logger.info(f"  ✓ ELIGIBLE")
            eligible_records.append(row)
        else:
            logger.info(f"  ✗ REJECTED: {result.rejection_reason}")

        # --- OTIMIZAÇÃO 1: Escrita imediata no disco (Append Mode) ---
        mode = 'a' if idx > 0 else 'w'
        pd.DataFrame([row]).to_csv(csv_path, mode=mode, header=(mode == 'w'), index=False)

        # --- OTIMIZAÇÃO 2: Limpeza forçada de memória ---
        del result
        if idx % 5 == 0:  # A cada 5 papers, força a limpeza do lixo da memória
            gc.collect()

        # Thermal management
        if idx < len(records) - 1:
            time.sleep(THERMAL_SLEEP_INTERVAL)

    logger.info(f"Saved all {len(records)} screening results to {csv_path.name}")

    # Processa e salva apenas os aprovados
    eligible_df = pd.DataFrame(eligible_records)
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
