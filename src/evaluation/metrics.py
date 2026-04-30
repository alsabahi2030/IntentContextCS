"""Evaluation metrics: BLEU, ROUGE-L, METEOR, USE, SIDE."""
import logging, numpy as np
from typing import Dict, List, Optional
logger = logging.getLogger(__name__)

def compute_bleu(ref, hyp):
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
    r, h = ref.lower().split(), hyp.lower().split()
    if not r or not h: return 0.0
    try: return sentence_bleu([r], h, weights=(0.25,0.25,0.25,0.25), smoothing_function=SmoothingFunction().method1)
    except: return 0.0

def compute_rouge_l(ref, hyp):
    from rouge_score.rouge_scorer import RougeScorer
    return RougeScorer(["rougeL"], use_stemmer=True).score(ref, hyp)["rougeL"].fmeasure

def compute_meteor(ref, hyp):
    import nltk
    from nltk.translate.meteor_score import meteor_score
    try: nltk.data.find("corpora/wordnet")
    except: nltk.download("wordnet", quiet=True); nltk.download("omw-1.4", quiet=True)
    r, h = ref.lower().split(), hyp.lower().split()
    if not r or not h: return 0.0
    try: return meteor_score([r], h)
    except: return 0.0

class USEScorer:
    def __init__(self, url=None):
        import tensorflow_hub as hub
        self.model = hub.load(url or "https://tfhub.dev/google/universal-sentence-encoder-large/5")
    def score(self, ref, hyp):
        e = self.model([ref, hyp]).numpy()
        return float(np.dot(e[0],e[1])/(np.linalg.norm(e[0])*np.linalg.norm(e[1])))

class SIDEScorer:
    def __init__(self, model_name="microsoft/codebert-base"):
        import torch; from transformers import AutoTokenizer, AutoModel
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval(); self._torch = torch
    def score(self, code, comment):
        with self._torch.no_grad():
            ec = self.model(**self.tokenizer(code,max_length=512,truncation=True,padding="max_length",return_tensors="pt").to(self.device)).last_hidden_state[:,0,:].cpu().numpy().flatten()
            em = self.model(**self.tokenizer(comment,max_length=512,truncation=True,padding="max_length",return_tensors="pt").to(self.device)).last_hidden_state[:,0,:].cpu().numpy().flatten()
        return float(np.dot(ec,em)/(np.linalg.norm(ec)*np.linalg.norm(em)))

def evaluate_single(ref, hyp, code="", use_scorer=None, side_scorer=None):
    r = {"bleu":compute_bleu(ref,hyp),"rouge":compute_rouge_l(ref,hyp),"meteor":compute_meteor(ref,hyp)}
    if use_scorer: r["use"] = use_scorer.score(ref, hyp)
    if side_scorer and code: r["side"] = side_scorer.score(code, hyp)
    return r

def evaluate_batch(samples, metrics=None):
    if not metrics: metrics = ["bleu","rouge","meteor"]
    use = USEScorer() if "use" in metrics else None
    side = SIDEScorer() if "side" in metrics else None
    all_s = {m:[] for m in metrics}
    for s in samples:
        ref, hyp = s.get("reference_comment",""), s.get("generated_comment","")
        if not ref or not hyp: continue
        scores = evaluate_single(ref, hyp, s.get("method_body",""), use, side)
        for m in metrics:
            if m in scores: all_s[m].append(scores[m])
    return {m: sum(v)/len(v) if v else 0 for m, v in all_s.items()}

def evaluate_by_intent(samples, metrics=None):
    by_i = {}
    for s in samples: by_i.setdefault(s.get("intent_label","unknown"),[]).append(s)
    return {i: evaluate_batch(ss, metrics) for i, ss in by_i.items()}
