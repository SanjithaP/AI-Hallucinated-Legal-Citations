"""
Shared helper functions used across the pipeline scripts.
"""
import time
import requests

OLLAMA_URL = "http://localhost:11434/api/generate"


def call_ollama(prompt: str, model: str = "llama3.2", timeout: int = 120, num_ctx: int = 8192, temperature: float = 0.0) -> str:
    """
    Calls a locally running Ollama model and returns its text response.
    Requires Ollama to be running locally (run `ollama serve` if it's not
    already running as a background service, and make sure you've pulled
    the model first: `ollama pull llama3.2`).

    num_ctx: the model's context window in tokens. Ollama defaults this to
    2048 if not set, which silently truncates anything longer -- for legal
    documents where the relevant text can be several thousand characters
    in, that default was cutting off real content before the model ever
    saw it. 8192 tokens is roughly 24-32k characters of headroom.

    temperature: Ollama defaults this to ~0.8, which means the SAME
    document and prompt can produce a different answer on different runs
    (confirmed directly: one case extracted "ChatGPT" correctly on one
    run and "Unidentified" on a re-run of the identical input). For a
    structured-field extraction task being validated against ground
    truth, that non-determinism makes the accuracy numbers themselves
    unstable from run to run. 0.0 makes the model's output close to
    deterministic (greedy decoding), which is what you want here.
    """
    resp = requests.post(
        OLLAMA_URL,
        json={
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"num_ctx": num_ctx, "temperature": temperature},
        },
        timeout=timeout,
    )
    resp.raise_for_status()
    return resp.json().get("response", "")


def safe_get(url: str, retries: int = 3, delay: float = 2.0, **kwargs) -> requests.Response | None:
    """
    GET a URL with retries and a polite delay. Returns None if all
    attempts fail (caller should check for None and skip/log).
    """
    headers = kwargs.pop("headers", {})
    headers.setdefault(
        "User-Agent",
        "Mozilla/5.0 (research project; Sanjitha Praveen, Binghamton University)",
    )
    for attempt in range(1, retries + 1):
        try:
            resp = requests.get(url, headers=headers, timeout=20, **kwargs)
            if resp.status_code == 200:
                return resp
            print(f"  [warn] {url} returned HTTP {resp.status_code} (attempt {attempt}/{retries})")
        except requests.RequestException as e:
            print(f"  [warn] {url} failed: {e} (attempt {attempt}/{retries})")
        time.sleep(delay)
    return None


# ---------------------------------------------------------------------------
# Shared label helpers for steps 3 and 4 (so the extractor and the scorer use
# exactly the same category definitions).
# ---------------------------------------------------------------------------
import re as _re

HALLUCINATION_TYPES = ["Fabricated Case Law", "False Quotes", "Misrepresented Case Law"]

SANCTION_LABELS = [
    "Warning or Admonishment",
    "Monetary Sanction or Costs",
    "Order to Show Cause",
    "Brief Struck or Case Dismissed",
    "Bar Referral or Suspension",
    "Training or CLE Required",
    "No Sanction",
    "Other",
]

_SANCTION_RULES = [
    ("NO_SANCTION", ["no sanction", "costs denied", "no exclusion"]),
    ("WARNING", ["warning", "admonish", "reprimand", "apology"]),
    ("MONETARY", ["monetary", "fine", "costs", "fees", "penalty", "pay"]),
    ("SHOW_CAUSE", ["show cause"]),
    ("STRUCK_DISMISSED", ["struck", "stricken", "dismiss", "forfeit", "excluded"]),
    ("BAR_REFERRAL", ["bar referral", "state bar", "struck off", "suspension", "register of"]),
    ("TRAINING", ["cle", "training", "ethics course", "certify", "disclosure"]),
]


def sanction_categories(text: str) -> set:
    """Map any sanction/outcome wording (tracker's or the model's) to a set of
    coarse categories. Empty set = could not be mapped."""
    t = (text or "").lower()
    found = set()
    for cat, words in _SANCTION_RULES:
        for w in words:
            # whole-word match for short tokens like 'cle', 'fine', 'pay'
            if len(w) <= 4:
                if _re.search(rf"\b{_re.escape(w)}\b", t):
                    found.add(cat); break
            elif w in t:
                found.add(cat); break
    return found


def hallucination_type_categories(text: str) -> set:
    """Map free text (tracker 'nature' or model output) to {fabricated, quote, misrep}."""
    t = (text or "").lower()
    found = set()
    if any(w in t for w in ["fabricat", "fictitious", "non-existent", "nonexistent"]):
        found.add("fabricated")
    if "quote" in t:
        found.add("quote")
    if "misrep" in t:
        found.add("misrep")
    return found


def parse_money(text: str):
    """Return a float dollar amount or None."""
    s = _re.sub(r"[^\d.]", "", text or "")
    try:
        v = float(s) if s else None
    except ValueError:
        return None
    return v if v else None


# ---- Keyword rules for hallucination type (tuned on DEV cases only) ----
_FAB_RE = _re.compile(r"non-?existent|fictitious|fabricat\w+ (?:case|cit|auth)|does not exist|do not exist|did not exist|could not (?:locate|find)|unable to (?:locate|find)|cannot (?:locate|find)|no such case|fake (?:case|cit)|bogus|made[- ]up|not a real", _re.I)
_QUOTE_RE = _re.compile(r"misquot|false quot|fabricated quot|(?:quote|quotation)s? (?:is|are|was|were)? ?not (?:found|contained|in)|does not appear in|do not appear in|no such (?:quote|language)", _re.I)
_MISREP_RE = _re.compile(r"does not (?:stand|say|support)|do not (?:stand|say|support)|mischaracteri|misrepresent|misstate|not support(?:ed)? (?:the|that)|inaccurate", _re.I)


def rule_hallucination_types(text: str) -> list:
    t = _re.sub(r"\s+", " ", text)
    out = []
    if _FAB_RE.search(t): out.append("fabricated")
    if _QUOTE_RE.search(t): out.append("quote")
    if _MISREP_RE.search(t): out.append("misrep")
    return out


# ---- Sanction rule: only the court's own non-hedged order sentences; default WARNING (tuned on DEV only) ----
import re
from collections import Counter
AI=re.compile(r"artificial intelligence|\bAI\b|generative|chatgpt|hallucinat|fictitious|fabricat|non-?existent|nonexistent|false citation|invalid citation|fake",re.I)
HEDGE=re.compile(r"\b(may|might|could|would|will|future|if|should|decline|declin\w+|not (?:impose|sanction)|no sanction|any)\b",re.I)
RULES=[("BAR_REFERRAL",r"refer\w* (?:\w+ ){0,6}(?:to )?(?:the )?(?:state )?bar|disciplinary|suspend\w*|disbar\w*"),
("MONETARY",r"\$\s?\d[\d,]*|(?:attorney'?s'? )?fees|monetary sanction|pay (?:a )?(?:fine|penalty)|costs"),
("STRUCK_DISMISSED",r"(?:brief|motion|filing|pleading|complaint|response)s? (?:is|are|be|was) (?:hereby )?(?:struck|stricken|dismissed)|strike[sd]? (?:the|plaintiff|defendant)|dismiss\w* (?:with|without) prejudice"),
("TRAINING",r"\bCLE\b|continuing legal education|training|course"),
("SHOW_CAUSE",r"show cause"),
("NO_SANCTION",r"declin\w+ to (?:impose|sanction)|no sanction|will not (?:impose|sanction)|decline to issue")]
def rule_sanction(t):
    t=re.sub(r"\s+"," ",t)
    sents=re.split(r"(?<=[.;!?])\s+",t)
    hits=Counter()
    for s in sents:
        if not AI.search(s) and not re.search(r"sanction|cite|citation|brief",s,re.I): continue
        if not re.search(r"sanction|ordered|order|pay|refer|admonish|warn|strike|struck|show cause|fine|fees",s,re.I): continue
        hedged=bool(HEDGE.search(s)) and not re.search(r"hereby|is ordered|are ordered|we (?:impose|sanction)|court (?:imposes|sanctions|orders)",s,re.I)
        if hedged: continue
        for c,p in RULES:
            if re.search(p,s,re.I): hits[c]+=1
    for c in ["BAR_REFERRAL","MONETARY","STRUCK_DISMISSED","TRAINING","SHOW_CAUSE","NO_SANCTION"]:
        if hits[c]>=MINH[c]: return c
    return "WARNING"
MINH={"BAR_REFERRAL":1,"MONETARY":2,"STRUCK_DISMISSED":2,"TRAINING":1,"SHOW_CAUSE":1,"NO_SANCTION":1}
