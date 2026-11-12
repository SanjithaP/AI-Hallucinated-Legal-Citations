# Automated Extraction and Verification of AI-Hallucinated Legal Citations

## What this is

A prototype pipeline for your CS 595 termination project. It:
1. Scrapes the case index from the public AI hallucination tracker
2. Downloads the actual source documents (not just the tracker's spreadsheet)
3. Uses a local LLM to extract structured fields from each document
4. Checks that extraction against the tracker's own hand-labeled fields
5. Verifies legal citations in a document against real case law (CourtListener)

## One-time setup

Open Terminal on your Mac and run:

```bash
cd "/Users/sanjithap/Documents/SANJITHA/Termination project"
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

You'll also need Ollama running locally with llama3.2 pulled (same setup as
your RAG project):

```bash
ollama pull llama3.2
```

(If `ollama serve` isn't already running in the background, start it in a
separate Terminal tab before running step 3.)

## Running the pipeline

Run these in order, from inside the `scripts/` folder:

```bash
cd scripts
python3 01_scrape_case_index.py
python3 02_download_documents.py
python3 03_extract_fields.py
python3 04_validate_extraction.py
```

Citation verifier is standalone, run it on any downloaded document:

```bash
python3 05_citation_verifier.py data/raw_docs/0001_SomeCase.pdf
```

## Important: this is a first draft, not a finished pipeline

I wrote this without being able to test it against the live sites (a
network restriction on my end, not yours). Specifically:

- **Step 1** (`01_scrape_case_index.py`) is the riskiest one. I based the
  parsing logic on what I could see of the page's structure, but I haven't
  confirmed the actual HTML layout. **Run this first, by itself**, and
  check `data/index/case_index.csv` — if it's empty or the columns look
  scrambled, paste me the console output and the first few rows of the
  CSV and I'll fix the parsing.
- It's currently limited to `MAX_PAGES = 3` (about 20-30 cases) so you can
  test the whole pipeline quickly before committing to scraping all
  2000+ cases. Once everything works end to end, bump that number up (or
  set it to `None`) in the script.
- The citation regex in step 5 is intentionally simple — it'll catch
  standard citations like "410 U.S. 113" but will miss some formats.
  That's fine for a first version; we can make it more sophisticated
  once the basic pipeline is working.

Basically: run step 1, tell me what happens, and we'll iterate from there
rather than trying to get everything perfect blind.
