# Automated Extraction and Verification of AI-Hallucinated Legal Citations

This is my CS 595 termination project for my M.S. in Computer Science at Binghamton University.

## Why I did this

Some lawyers and people who represent themselves have used AI tools to write court documents, and the AI made up case citations that do not exist. Courts have started sanctioning people for this. A public tracker (by Damien Charlotin) lists these cases, but it is only a spreadsheet of case pages. I wanted to see if I could read the court documents automatically, pull out the key facts, and check the citations myself.

## What my pipeline does

1. Scrapes the case list from the public AI hallucination tracker (1,000 rows, 852 distinct cases after I removed duplicates).
2. Downloads the court document for each case (835 documents).
3. Pulls out four fields from each document: type of hallucination, sanction, AI tool used, and money amount.
4. Compares my extraction with the tracker's own labels, using a dev half (even case numbers) and a test half (odd case numbers) so I am not grading on data I tuned on.
5. Finds every citation in each document and looks it up on CourtListener (15,271 citations from 755 documents).
6. Takes the citations that were not found and tries to flag the ones that look fake.
7. Checks the found citations for a wrong case name, where a real citation number is attached to a different case.
8. Logs the experiments in MLflow, and repeats the analysis in Databricks (PySpark) and Snowflake (SQL).

For extraction I use simple keyword rules for the hallucination type and the sanction, and a local Llama 3.2 model (through Ollama) only for the AI tool and the money amount. I also tried a trained model (TF-IDF + logistic regression) and compared it with the rules.

## Folder layout

- `scripts/` has the numbered scripts, which I run in order, and `utils.py`
- `scripts/sql/` has the Snowflake setup and queries
- `scripts/databricks_upload/` has the four CSV files I used in Databricks and Snowflake
- `scripts/archive/` has older versions and one-off fix scripts that I kept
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
python3 01_scrape_case_index.py                 # add --pages and --max-new to add more cases
python3 02_download_documents.py
python3 03_extract_fields.py --split all        # for new cases, --min-case N --out ... is used
python3 04_validate_extraction.py data/extracted/extracted_fields_v3_llama3.2.csv
python3 06_batch_citation_verification.py       # resumable, CourtListener rate limits slow it down
python3 18_remove_duplicate_cases.py --apply    # run without --apply first to see the dry run
python3 07_extract_not_found_context.py
python3 08_build_labeling_sample.py
python3 09_fake_citation_labeler.py
python3 10_fake_citation_classifier.py
python3 11_flag_not_found_citations.py
python3 15_case_name_mismatch_check.py
python3 17_check_old_labels.py                  # blind re-check of 30 old labels
python3 19_supervised_extraction_experiment.py  # trained model vs keyword rules
python3 13_export_for_databricks.py
python3 12_log_experiments_mlflow.py            # or --only-supervised for just the step 19 runs
```

`05_citation_verifier.py` checks one document at a time, and script 06 uses it for all of them. `16_score_review_labels.py` scores hand-labeled review sheets. `14_databricks_pipeline_notebook.py` is the notebook I ran in Databricks, and `sql/01_snowflake_setup.sql` and `sql/02_analysis_queries.sql` are the Snowflake files.

## My results

These are the numbers I measured. The sample sizes are small in places, so please read them with that in mind.

**The data**
- 852 distinct cases (150 from my first version and 702 added later), 835 downloaded documents.
- 755 documents were checked on CourtListener. 80 were not checked because the API rate limit made it too slow.
- 215 documents had no citations that my pattern could find (187 non-US, 28 US).

**Extraction (test half = odd case numbers)**
- First 150 cases (75 in the test half): hallucination type F1 0.712 (v1 0.529, v2 0.581, v3 0.712; always guessing "fabricated" gives 0.62). Sanction 60.0% (36 of 60) against 51.7% for always guessing the most common answer.
- 681 newer cases (346 in the test half): type F1 0.716 against 0.638 for the baseline. Sanction 50.9%, which is the same as the baseline, so the rules do not help there.
- AI tool: 8 of 45 correct (17.8%) on the new cases and 2 of 10 on the first ones. Few cases name a tool in the tracker, so I do not trust this number.
- Money amount: the model agrees with the tracker on whether an amount exists in 89.0% of the new cases (93.3% on the first 75). When both have an amount it is the same amount in 59 of 84 (70.2%). Only 15% of cases have a penalty, so always saying "none" would already give about 85%.
- The rules are weaker on documents that are not in English or not from US courts.

**Trained model against rules (script 19, 421 test cases)**
- Keyword rules: type F1 0.716 (precision 0.73, recall 0.70), sanction 52.8% (149 of 282).
- TF-IDF + logistic regression, settings picked by cross-validation inside the dev half only: type F1 0.734 (precision 0.64, recall 0.86), sanction 64.9% (183 of 282, baseline 51.1%).
- The trained model finds more real types but also makes more wrong guesses, and it gets fewer cases exactly right (108 of 408 against 149). The sanction result is the clearer gain.

**Citation lookup on CourtListener (15,271 citations)**
- Normal reporter citations like `410 U.S. 113`: 70.8% were found (9,007 of 12,713). For US cases the not-found rate was 20.1%.
- Westlaw and Lexis citations like `2023 WL 123456`: 7 of 2,558 found (0.3%). CourtListener does not have these, so a missing result does not mean the citation is fake.
- 969 reporter citations were ambiguous (more than one match).

**Flagging fake citations**
- I labeled 200 not-found citations (27 were fake). Llama 3.2 as a labeler got F1 0.50, Llama 3.1 8B got 0.37, and a 150-character keyword rule got 0.29.
- None of the 27 fake citations appeared in more than one case, while 83 of the 173 other labeled citations did. Removing flags that are cited in 2 or more cases moves the Llama F1 from 0.50 to 0.66.
- A small logistic regression with 23 features, cross-validated by document, got F1 about 0.75 (precision 0.65, recall 0.89 at threshold 0.5).
- I re-checked 30 of my old labels blind (15 fake and 15 others), and all 30 agreed with the earlier labels.
- On all 5,280 not-found citations the flags were: Llama 595, keyword rule 299, both 127.

**Wrong case name check (exploratory)**
- 5,263 found citations had a case name I could read from the document, and 236 of them had a name that was very different from CourtListener's name (similarity below 0.5).
- On the first version, I checked a sample of 12 by hand: for 7 the court's own text says the case does not exist or is cited wrongly, 2 were the same case in a different style, 1 was caused by a bug that I fixed, and for 2 I could not tell. I have not checked the new ones by hand, so I treat this as a first result only.

**Databricks and Snowflake**
- Both hold the same data (852 cases, 15,271 citations, 5,280 flags, 756 extracted rows) and gave the same answers.
- Reporter citations are found 70.8% of the time and WL/Lexis 0.3%. Pro se litigants (345 US cases) and lawyers (237) have almost the same flags per case (1.01 and 0.94), so I do not claim one group is worse.
- The same not-found citation can appear in many cases. For example `678 F. Supp. 3d 443` is cited in 18 cases. Most of these are probably real cases that CourtListener does not have, not fake ones.

## Mistakes I made and fixed

- At first I downloaded the tracker's own case pages instead of the court documents for the new cases. Those pages contain the tracker's labels, so the extraction scored almost perfectly. I noticed the perfect recall, deleted those files and downloaded the real documents again.
- The tracker listed some cases twice under different links. This gave 148 duplicates, which inflated the counts and broke the "cited in 2+ cases" feature. Script 18 finds and removes them.

## Limitations

- Only 27 fake citations in my labeled set, so the F1 scores can change a lot.
- Some of my labels were made with the help of an LLM. I re-checked 30 of them by hand, but not all.
- CourtListener only covers US cases, so foreign cases and Westlaw/Lexis citations cannot be checked this way.
- The documents are recent cases from one tracker, so results may not carry over to other sources.
- A flag means "not found and looks suspicious", not "proven fake". A real citation that CourtListener lacks can be flagged.
- The AI tool field has very few labeled examples.
- CourtListener lookups only use the first 64,000 characters of each document.
- 80 documents were never checked on CourtListener.

## Tools

Python, pandas, scikit-learn, Ollama (Llama 3.2 and Llama 3.1 8B), CourtListener API, MLflow, Databricks (PySpark, Delta tables, Spark SQL), Snowflake.
