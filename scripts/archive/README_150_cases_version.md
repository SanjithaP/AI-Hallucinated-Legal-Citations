# Automated Extraction and Verification of AI-Hallucinated Legal Citations

This is my CS 595 termination project for my M.S. in Computer Science at Binghamton University.

## Why I did this

Some lawyers have used AI tools to write court documents, and the AI made up case citations that do not exist. Courts have started sanctioning lawyers for this. A public tracker lists these cases, but it is only a spreadsheet. I wanted to see if I could take the real court documents behind it, pull out the important details automatically, and check whether the citations in them are real.

## What my pipeline does

1. Scrapes the case list from the public AI hallucination tracker (150 cases).
2. Downloads the court document for each case.
3. Pulls out four fields from each document: type of hallucination, sanction, AI tool used, and money amount.
4. Compares my extraction with the tracker's own labels, using a dev half and a test half so I am not grading on data I tuned on.
5. Finds every citation in each document and looks it up on CourtListener (3,587 citations).
6. Takes the citations that were not found and tries to flag the ones that look fake.
7. Checks the found citations for a wrong case name, where a real citation number is attached to a different case.
8. Logs the experiments in MLflow, and repeats the analysis in Databricks (PySpark) and Snowflake (SQL).

For extraction I use simple keyword rules for the hallucination type and the sanction, and a local Llama 3.2 model (through Ollama) only for the AI tool and the money amount. The rules worked better than the LLM for the first two.

## Folder layout

- `scripts/` has the numbered scripts, which I run in order, and `utils.py`
- `scripts/sql/` has the Snowflake setup and queries
- `scripts/databricks_upload/` has the four CSV files I used in Databricks and Snowflake
- `scripts/archive/` has older versions that I kept
- `scripts/data/` has the case index, extracted fields, citation results and my labeled samples

The downloaded court documents are not in this repo because of their size. Script 02 downloads them again.

## How to set it up

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

You also need:
- Ollama with the models pulled: `ollama pull llama3.2` and `ollama pull llama3.1:8b`
- A free CourtListener API token, saved in a file named `courtlistener_token.txt` in the project folder. This file is in `.gitignore`, so it does not get uploaded.

## How to run it

Run these from inside the `scripts/` folder:

```bash
python3 01_scrape_case_index.py
python3 02_download_documents.py
python3 03_extract_fields.py --split all
python3 04_validate_extraction.py data/extracted/extracted_fields_v3_llama3.2.csv
python3 06_batch_citation_verification.py
python3 07_extract_not_found_context.py
python3 08_build_labeling_sample.py
python3 09_fake_citation_labeler.py
python3 10_fake_citation_classifier.py
python3 11_flag_not_found_citations.py
python3 15_case_name_mismatch_check.py
python3 13_export_for_databricks.py
python3 12_log_experiments_mlflow.py
```

`05_citation_verifier.py` checks one document at a time, and script 06 uses it for all of them. `14_databricks_pipeline_notebook.py` is the notebook I ran in Databricks.

## My results

These are the numbers I measured. The sample sizes are small, so please read them with that in mind.

**Extraction (on the test half)**
- Hallucination type: F1 of about 0.71. Always guessing "fabricated" gives 0.62.
- Sanction: 60.0% (36 of 60) compared with 51.7% for always guessing the most common answer. A small gain, on a small sample.
- AI tool: 2 of 10 correct. Only 16 of the 150 cases name a tool in the tracker (10 in the test half), so I do not trust this number.
- Money amount: the model agrees with the tracker on whether an amount exists in 93.3% of cases (70 of 75). When both have an amount, it is the same amount in 9 of 12.

**Citation lookup on CourtListener**
- Normal citations like `410 U.S. 113`: about 67% were found.
- Westlaw and Lexis citations like `2023 WL 123456`: almost none were found (about 0.3%). CourtListener does not have these, so a missing result does not mean the citation is fake.

**Flagging fake citations**
- I labeled 200 not-found citations (27 were fake). The Llama 3.2 labeler got F1 0.50 (precision 0.36, recall 0.82). A small classifier on top of it got 0.58 with cross-validation by document.
- None of the 27 fake citations appeared in more than one case, so I use "cited in 2 or more cases" to remove some false flags.

**Wrong case name check (exploratory)**
- 1,230 found citations had a case name I could read from the document, and 51 of them had a name that was very different from CourtListener's name.
- I checked a random sample of 12. For 7, the court's own text says the case does not exist or is cited wrongly. 2 were the same case written in a different style. 1 was caused by a bug that I fixed. For 2, I could not tell.
- 12 is too few to give a real percentage, so I treat this as a first result only.

## Limitations

- Only 27 fake citations in my labeled set, so the F1 score can change a lot.
- Some of my labels were made with the help of an LLM, and I reviewed only part of them by hand.
- CourtListener only covers US cases, so foreign cases and Westlaw/Lexis citations cannot be checked this way.
- The extraction test uses only 75 cases.
- The wrong-name check was only tested on 12 examples.
- 150 cases is small compared to the whole tracker. Scaling to more cases is the next step.

## Tools

Python, pandas, scikit-learn, Ollama (Llama 3.2 and Llama 3.1 8B), CourtListener API, MLflow, Databricks (PySpark, Delta tables, Spark SQL), Snowflake, DuckDB.
