r"""
Step 5: Citation verification tool.

Given a legal document, find every case-law citation in it and check
each one against CourtListener's database to see whether it's real.

This is a standalone tool -- point it at any of your downloaded
documents (or any other legal text file) to test it.

Usage:
    python 05_citation_verifier.py data/raw_docs/0001_SomeCase.pdf

Requires a free CourtListener API token -- see courtlistener_token.txt
setup below.

## Setup: CourtListener API token

1. Create a free account at https://www.courtlistener.com
2. Log in, go to https://www.courtlistener.com/profile/api-token/ and
   get your token.
3. From the project's ROOT folder (one level up from scripts/), save
   just the token (no quotes, no extra text) to a file named
   courtlistener_token.txt:

       cd "/Users/sanjithap/Documents/SANJITHA/Termination project"
       echo "your-token-here" > courtlistener_token.txt

   This script reads that file automatically. Keeping the token in its
   own file (instead of pasted into a script) keeps it out of anything
   you might later commit or share -- add courtlistener_token.txt to
   .gitignore too.

## v3 NOTE: switched to the purpose-built citation-lookup endpoint

v1/v2 used a hand-written regex to guess at citations, then checked
each guess with the generic full-text /search/ endpoint. Testing
exposed two problems with that approach:

1. The regex either matched PDF artifacts (page numbers, "Filed" dates)
   as fake citations, or -- even after tightening it to require a real
   reporter abbreviation -- the /search/ endpoint itself turned out to
   be a loose, token-based full-text search, not a citation-exact
   lookup. One checked result made this obvious: searching for
   "282 F.3d 83" returned a "top match" whose own citation was printed
   as "282 A.3d 739" -- a completely different reporter and page. The
   search was matching on stray overlapping tokens, not verifying the
   citation itself. That's a real accuracy risk for a tool whose whole
   job is telling you whether a citation is real.

CourtListener has a dedicated /citation-lookup/ endpoint built exactly
for this (citation-hallucination checking), backed by Eyecite --
Harvard Library Innovation Lab's citation parser, validated against
CourtListener's 18M+ citation database. It finds AND verifies every
citation in a block of text in one call, so the hand-written regex and
reporter list aren't needed anymore -- Eyecite's parsing is more
thorough than anything written here would be.

Its throttle is separate from the general API limits: 60 valid
citations per minute, up to 250 citations and 64,000 characters per
request (about 50 pages). All but the longest of these documents fit
in a single request; for one that doesn't, this script truncates and
says so.
"""
import argparse
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, ".")
from pypdf import PdfReader
import requests

CITATION_LOOKUP_URL = "https://www.courtlistener.com/api/rest/v4/citation-lookup/"
TOKEN_FILE = Path("../courtlistener_token.txt")
MAX_TEXT_CHARS = 64000  # the endpoint's own documented cap


def load_token() -> str | None:
    if TOKEN_FILE.exists():
        token = TOKEN_FILE.read_text(encoding="utf-8").strip()
        if token:
            return token
    return None


def extract_text(path: str) -> str:
    if path.lower().endswith(".pdf"):
        reader = PdfReader(path)
        raw = "\n".join(page.extract_text() or "" for page in reader.pages)
    else:
        with open(path, encoding="utf-8", errors="ignore") as f:
            raw = f.read()
    # NOTE: earlier versions collapsed all whitespace to single spaces here,
    # which was needed for the old hand-written regex (so a citation split
    # across a PDF line break still matched). Eyecite does not need that, and
    # testing showed collapsing whitespace was actively hurting short-form
    # pincite resolution -- e.g. 91 F.4th at 615 came back NOT FOUND even
    # though the full citation 91 F.4th 610 two sentences earlier was
    # FOUND, while other pincites resolved fine. Eyecite uses the document's
    # paragraph/line structure to figure out which earlier full citation a
    # short at ___ pincite refers back to, and squashing everything onto
    # one line breaks that. So: only trim, do not collapse internal
    # whitespace/newlines.
    return raw.strip()


def describe_result(item: dict) -> str:
    status = item.get("status")
    citation = item.get("citation", "?")
    if status == 200:
        clusters = item.get("clusters") or []
        case_name = "unknown case"
        if clusters:
            c = clusters[0]
            case_name = c.get("case_name") or c.get("caseName") or c.get("case_name_short") or case_name
        return f"{citation:25s} -> FOUND (top match: {case_name})"
    elif status == 404:
        return f"{citation:25s} -> NOT FOUND -- possible hallucination"
    elif status == 300:
        return f"{citation:25s} -> AMBIGUOUS (matches multiple cases -- {item.get('error_message', '')})"
    elif status == 400:
        return f"{citation:25s} -> UNRECOGNIZED REPORTER -- {item.get('error_message', '')}"
    else:
        return f"{citation:25s} -> status {status}: {item.get('error_message', '')}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("path", help="Path to a document (PDF or text/HTML)")
    args = parser.parse_args()

    token = load_token()
    if not token:
        print(f"No API token found at {TOKEN_FILE.resolve()}.")
        print("See this script's docstring for setup steps.")
        sys.exit(1)

    headers = {
        "User-Agent": "Mozilla/5.0 (research project; Sanjitha Praveen, Binghamton University)",
        "Authorization": f"Token {token}",
    }

    text = extract_text(args.path)
    if len(text) > MAX_TEXT_CHARS:
        print(f"[note] document is {len(text)} chars, truncating to the endpoint's {MAX_TEXT_CHARS}-char limit")
        text = text[:MAX_TEXT_CHARS]

    print(f"Submitting {args.path} ({len(text)} chars) to CourtListener's citation-lookup API...\n")

    resp = requests.post(
        CITATION_LOOKUP_URL,
        data={"text": text},
        headers=headers,
        timeout=60,
    )

    if resp.status_code == 401:
        print("HTTP 401 Unauthorized -- the API token is missing or invalid.")
        print(f"Check {TOKEN_FILE.resolve()}")
        sys.exit(1)

    if resp.status_code == 429:
        body = {}
        try:
            body = resp.json()
        except ValueError:
            pass
        print(f"HTTP 429 rate-limited. {body.get('wait_until', '')}".strip())
        sys.exit(1)

    if resp.status_code not in (200, 300):
        print(f"HTTP {resp.status_code}: {resp.text[:500]}")
        sys.exit(1)

    try:
        results = resp.json()
    except ValueError:
        print("Couldn't parse JSON response.")
        print(resp.text[:1000])
        sys.exit(1)

    if not isinstance(results, list):
        results = [results]

    print(f"Found {len(results)} citation(s):\n")
    for item in results:
        print("  " + describe_result(item))


if __name__ == "__main__":
    main()
