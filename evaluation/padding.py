"""left padding corrupts shift-by-one sentence log-probabilities.

Usage: python padding.py [model_id]
"""
import sys
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

sys.stdout.reconfigure(encoding="utf-8")
MODEL = sys.argv[1] if len(sys.argv) > 1 else "speakleash/Bielik-1.5B-v3"
SHORT = "A my nic nie robimy."
LONG = "A nerwowe ruchy nikomu nie wyszłyby na dobre, ani teraz, ani potem."

tokenizer = AutoTokenizer.from_pretrained(MODEL)
tokenizer.pad_token = tokenizer.eos_token
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).eval()


def compute_log_probabilities_for_batch(input_texts):
    # Same as compute_log_probabilities_for_batch in Inferential_code.ipynb
    inputs = tokenizer(input_texts, return_tensors="pt", padding=True, truncation=True)
    input_ids, attention_mask = inputs["input_ids"], inputs["attention_mask"]
    with torch.no_grad():
        logits = model(input_ids, attention_mask=attention_mask).logits
    log_probs = torch.log_softmax(logits[:, :-1, :], dim=-1)
    target = log_probs.gather(-1, input_ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    target = target * attention_mask[:, 1:].to(log_probs.dtype)
    return target.sum(-1).tolist(), attention_mask[:, 1:].sum(-1).tolist()


print(f"Model: {MODEL}")
print(f"Tokenizer default padding_side: {tokenizer.padding_side}")
print(f'Sentence: "{SHORT}"\n')
print(f"{'padding':8s} {'alone':>18s} {'batched with longer':>22s}")
for side in ("left", "right"):
    tokenizer.padding_side = side
    (a,), (na,) = compute_log_probabilities_for_batch([SHORT])
    (b, _), (nb, _) = compute_log_probabilities_for_batch([SHORT, LONG])
    print(f"{side:8s} {a:10.3f} ({na} tok) {b:13.3f} ({nb} tok)")

try:
    from minicons import scorer
    ref = scorer.IncrementalLMScorer(model, "cpu", tokenizer=AutoTokenizer.from_pretrained(MODEL))
    print(f"\nminicons reference: {ref.sequence_score([SHORT], reduction=lambda x: x.sum(0).item())[0]:.3f}")
except ImportError:
    pass
