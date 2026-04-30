"""
Reasoning-LLM-based Context Selection Strategy
Uses a reasoning LLM (DeepSeek-R1, GPT-o1) to assess context relevance.
"""

import os
import re
import json
from typing import Dict, List, Optional
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

INTENT_DESCRIPTIONS = {
    "what": "Describes the functionality of the method",
    "why": "Explains the reason why the method is provided or its design rationale",
    "how-to-use": "Describes the usage or expected setup of using the method",
    "how-it-is-done": "Describes the implementation details of the method",
    "property": "Asserts properties including pre-conditions or post-conditions",
}

CONTEXT_TYPE_MAP = {
    "class attribute": "class_attribute",
    "class_attribute": "class_attribute",
    "attribute": "class_attribute",
    "sibling": "sibling",
    "caller": "caller",
    "callee": "callee",
    "project": "project",
}


class ReasoningLLMSelector:
    """Use a reasoning LLM to select relevant contexts."""

    def __init__(self, model: str = "deepseek-reasoner", prompt_template_path: str = None):
        self.model = model

        if "deepseek" in model.lower():
            self.client = OpenAI(
                api_key=os.getenv("DEEPSEEK_API_KEY"),
                base_url="https://api.deepseek.com"
            )
        else:
            self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

        # Load prompt template
        template_path = prompt_template_path or "prompts/context_selection.txt"
        with open(template_path, "r") as f:
            self.prompt_template = f.read()

    def build_prompt(self, method_code: str, intent: str,
                     reference_comment: str, contexts: Dict[str, str]) -> str:
        """Build the selection prompt from template."""
        return self.prompt_template.format(
            method_code=method_code,
            intent_description=INTENT_DESCRIPTIONS.get(intent, intent),
            reference_comment=reference_comment,
            class_attributes=contexts.get("class_attribute", "N/A"),
            siblings=contexts.get("sibling", "N/A"),
            callers=contexts.get("caller", "N/A"),
            callees=contexts.get("callee", "N/A"),
            project_info=contexts.get("project", "N/A"),
        )

    def parse_response(self, response_text: str) -> List[str]:
        """Parse the LLM response to extract selected context types."""
        # Look for "Selected Contexts: [Type1, Type2]"
        match = re.search(r"Selected Contexts?:\s*\[([^\]]+)\]", response_text, re.IGNORECASE)
        if not match:
            # Fallback: look for context type names
            selected = []
            for name, key in CONTEXT_TYPE_MAP.items():
                if name.lower() in response_text.lower():
                    if key not in selected:
                        selected.append(key)
            return selected[:2]

        types_str = match.group(1)
        raw_types = [t.strip().strip('"').strip("'").lower() for t in types_str.split(",")]

        selected = []
        for rt in raw_types:
            for name, key in CONTEXT_TYPE_MAP.items():
                if name in rt and key not in selected:
                    selected.append(key)
                    break
        return selected

    def select(self, method_code: str, intent: str,
               reference_comment: str, contexts: Dict[str, str]) -> List[str]:
        """Run reasoning-LLM context selection for a single sample."""
        prompt = self.build_prompt(method_code, intent, reference_comment, contexts)

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=1024,
            )
            response_text = response.choices[0].message.content
            return self.parse_response(response_text)
        except Exception as e:
            print(f"  LLM selection error: {e}")
            return []
