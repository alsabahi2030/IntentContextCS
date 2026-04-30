"""LLM-Based Intent-Specific Comment Generator (Figure 5 prompt)."""
import logging
from typing import Dict, List
from openai import OpenAI
logger = logging.getLogger(__name__)

INTENT_INST = {"what":"describe the functionality","why":"explain the design rationale",
    "how-to-use":"describe how to use the method","how-it-is-done":"describe implementation details",
    "property":"assert properties of the method"}

class CommentGenerator:
    def __init__(self, model="deepseek-reasoner", api_key=None, base_url="https://api.deepseek.com",
                 temperature=0.0, max_tokens=512):
        self.model, self.temp, self.max_tok = model, temperature, max_tokens
        self.client = OpenAI(api_key=api_key, base_url=base_url)

    def generate(self, method_code, intent, contexts):
        inst = INTENT_INST.get(intent.lower().replace("_","-"), "describe the method")
        ctx_block = "\n\n".join(f"#### {k.replace('_',' ').title()} Context:\n{v}" for k,v in contexts.items() if v.strip())
        if not ctx_block: ctx_block = "No additional context."
        prompt = f"""You are an expert programmer. Generate a concise comment that should {inst}.

### Target Method:\n{method_code}

### Contexts:\n{ctx_block}

Output only the comment text (1-2 sentences)."""
        try:
            r = self.client.chat.completions.create(model=self.model,
                messages=[{"role":"user","content":prompt}], temperature=self.temp, max_tokens=self.max_tok)
            return r.choices[0].message.content.strip().strip("\'\"")
        except Exception as e:
            logger.error(f"Generation error: {e}"); return ""

    def generate_batch(self, samples, selection_fn=None):
        results = []
        for i, s in enumerate(samples):
            intent = s.get("intent_label", s.get("intent","what"))
            code = s.get("method_body","")
            types = selection_fn(s) if selection_fn else ["caller","callee","sibling","class_attribute","project"]
            ctx = {}
            for t in types:
                v = s.get(f"{t}_context", s.get(t, ""))
                if isinstance(v, list): v = "\n".join(v)
                if v.strip(): ctx[t] = v
            comment = self.generate(code, intent, ctx)
            results.append({**s, "generated_comment": comment})
            if (i+1) % 10 == 0: logger.info(f"Generated {i+1}/{len(samples)}")
        return results
