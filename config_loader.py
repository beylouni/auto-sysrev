import json
import os
from pathlib import Path
from typing import Dict, Any, List

CONFIG_FILE_PATH: Path = Path("review_config.json")

class ConfigLoader:
    """Handles parsing and interactive creation of the review configuration."""

    def load_config(self) -> Dict[str, Any]:
        """Load configuration from review_config.json. Run wizard if missing."""
        if not os.path.exists(CONFIG_FILE_PATH):
            return self.__run_interactive_wizard()
            
        with open(CONFIG_FILE_PATH, "r") as f:
            return json.load(f)

    def __run_interactive_wizard(self) -> Dict[str, Any]:
        print("=" * 80)
        print("Welcome to auto-sysrev Configuration Wizard!")
        print("It looks like you don't have a configuration set up yet.")
        print("Let's configure your Systematic Literature Review pipeline.")
        print("=" * 80)

        config: Dict[str, Any] = {}

        config["project_name"] = input("\nEnter Project Name [My SLR Project]: ").strip() or "My SLR Project"
        
        print("\n--- INGESTION SETTINGS ---")
        config["openalex_query"] = input('OpenAlex Boolean Query [e.g. ("machine learning") AND ("healthcare")]:\n> ').strip()
        
        max_papers_input: str = input("Maximum papers to ingest [200]: ").strip()
        config["max_papers"] = int(max_papers_input) if max_papers_input.isdigit() else 200

        print("\n--- SCREENING SETTINGS ---")
        config["screening_criteria"] = input("Describe the Criteria (e.g. 'Include clinical prediction models. Reject pure animal studies.'):\n> ").strip()
        
        default_screening_prompt: str = (
            "<|think|>\n"
            "You are a highly specialized reviewer for a Systematic Literature Review.\n"
            "Your task is to identify relevant papers evaluated against criteria.\n"
            "CRITERIA:\n{criteria}\n\n"
            "DECISION LOGIC:\n- If it meets the rules, it is ELIGIBLE.\n- Otherwise it is REJECTED.\n"
            "Provide your decision in the required JSON format. If REJECTED, specify exactly why."
        )
        print("\nCustom System Prompt for Screening (Leave empty for default):")
        custom_screening: str = input("> ").strip()
        config["screening_prompt"] = custom_screening if custom_screening else default_screening_prompt

        print("\n--- EXTRACTION SETTINGS ---")
        print("Define the data fields you want to extract from the PDFs.")
        
        default_extraction_prompt: str = (
            "You are an expert research assistant for a Systematic Literature Review.\n"
            "**Full Paper Text (First pages):**\n\n{full_text}\n\n"
            "=========================================\n"
            "**CRITICAL INSTRUCTIONS:**\n"
            "Based on the text above, extract the methodological details.\n"
            "Special instructions: {instructions}\n"
            "- If information is missing, write 'Not mentioned'.\n"
            "You MUST respond with ONLY a valid JSON object matching the requested schema. "
            "Do NOT include greetings or explanations."
        )
        print("\nCustom System Prompt for Extraction (Leave empty for default):")
        custom_extraction_sys: str = input("> ").strip()
        config["extraction_prompt"] = custom_extraction_sys if custom_extraction_sys else default_extraction_prompt

        print("\nProvide special instructions to the LLM during extraction (Leave empty for none):")
        config["extraction_instructions"] = input("> ").strip()

        fields: List[Dict[str, str]] = []
        print("\nLet's add extraction fields. Press Enter with empty name to finish.")
        while True:
            field_name: str = input("Field Name (e.g., 'dataset_used', 'limitations'): ").strip()
            field_name = field_name.replace(" ", "_") # ensure safe property name
            if not field_name:
                if not fields:
                    print("You must add at least one field!")
                    continue
                break
                
            field_desc: str = input(f"Description for '{field_name}' (e.g., 'Which datasets are used?'): ").strip()
            fields.append({"name": field_name, "description": field_desc})
            
        config["extraction_fields"] = fields

        with open(CONFIG_FILE_PATH, "w") as f:
            json.dump(config, f, indent=4)
            
        print(f"\n✓ Configuration saved to '{CONFIG_FILE_PATH}'!")
        return config
