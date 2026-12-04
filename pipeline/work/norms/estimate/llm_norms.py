"""Step 2 (server, GPU) of the LLM few-shot comparison. Open-weight model only.
For each held-out word: (1) visual strength 0–5 as the expected value over the next-token probabilities of the digits
0..5 (Lancaster instruction "to what extent do you experience WORD by seeing", few-shot examples from both ends,
Martínez et al. 2024 style); (2) for nouns only, P(yes) that the word refers to a physical entity.
No labels are read here. Deterministic (no sampling).
Run on the server:
  python llm_norms.py --model Qwen/Qwen2.5-7B-Instruct --inp llm_input --out llm_preds.csv
Output CSV: word, vis_expected, vis_argmax, phys_p_yes (empty for non-nouns), model."""
import argparse, json, math
import pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForCausalLM

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct"); ap.add_argument("--inp", default="llm_input")
ap.add_argument("--out", default="llm_preds.csv"); ap.add_argument("--batch", type=int, default=32)
a = ap.parse_args()
words = pd.read_csv(f"{a.inp}/heldout_words.csv", keep_default_na=False); fs = json.load(open(f"{a.inp}/fewshot.json"))
tok = AutoTokenizer.from_pretrained(a.model); tok.padding_side = "left"
if tok.pad_token is None: tok.pad_token = tok.eos_token
try:
    import accelerate  # noqa: F401  (multi-GPU / auto placement when available)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, device_map="auto").eval()
except ImportError:
    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16).to(dev).eval()

SYS = "You are a careful participant in a psycholinguistic rating study. Answer with exactly one token."
VQ = ("To what extent do you experience '{w}' by seeing? Rate from 0 (not experienced at all by seeing) "
      "to 5 (experienced greatly by seeing). Answer with a single digit 0-5.")
PQ = ("As a noun, does '{w}' refer to a physical entity — something with physical existence, such as an object, "
      "a living thing, a substance, or a physical process — rather than an abstract idea, quality, or social event? "
      "Answer Yes or No.")
def chat(q, shots, w):
    m = []
    for sw, ans in shots: m += [{"role": "user", "content": q.format(w=sw)}, {"role": "assistant", "content": ans}]
    m.append({"role": "user", "content": q.format(w=w)})
    try:
        return tok.apply_chat_template([{"role": "system", "content": SYS}] + m, tokenize=False, add_generation_prompt=True)
    except Exception:                                   # templates without a system role: fold it into the first turn
        m[0] = {"role": "user", "content": SYS + "\n\n" + m[0]["content"]}
        return tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
vshots = [(w, str(int(round(v)))) for w, v in fs["visual"]]
pshots = [(w, "Yes" if y == "yes" else "No") for w, y in fs["physical"]]
def one_token(s):
    """Token id the model emits first for answer s; refuse tokenizers that need a separate leading-space piece."""
    ids = [i for i in tok.encode(s, add_special_tokens=False) if tok.decode([i]).strip()]
    if len(ids) != 1: raise SystemExit(f"answer '{s}' is not a single token for {a.model}: {tok.encode(s, add_special_tokens=False)}")
    return ids[0]
DIG = [one_token(str(k)) for k in range(6)]; YES, NO = one_token("Yes"), one_token("No")
print("answer tokens:", [tok.decode([i]) for i in DIG + [YES, NO]], flush=True)

@torch.no_grad()
def last_logits(prompts):
    enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
    return model(**enc).logits[:, -1, :].float()

rows = []
W = words.word.tolist(); N = words.noun.astype(bool).tolist()
for i in range(0, len(W), a.batch):
    ws = W[i:i + a.batch]
    p = torch.softmax(last_logits([chat(VQ, vshots, w) for w in ws])[:, DIG], -1).cpu()
    ev = (p * torch.arange(6)).sum(1).tolist(); am = p.argmax(1).tolist()
    nouns = [w for w, n in zip(ws, N[i:i + a.batch]) if n]; py = {}
    if nouns:
        q = torch.softmax(last_logits([chat(PQ, pshots, w) for w in nouns])[:, [YES, NO]], -1)[:, 0].cpu().tolist()
        py = dict(zip(nouns, q))
    for w, e, m_ in zip(ws, ev, am): rows.append(dict(word=w, vis_expected=e, vis_argmax=m_, phys_p_yes=py.get(w, math.nan), model=a.model))
    if (i // a.batch) % 20 == 0: print(f"{i + len(ws)}/{len(W)}", flush=True)
pd.DataFrame(rows).to_csv(a.out, index=False); print("wrote", a.out, len(rows))
