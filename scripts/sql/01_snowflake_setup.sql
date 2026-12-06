-- Snowflake setup for the hallucinated-citations project.
-- Run in a Snowsight worksheet (Projects > Worksheets). Run each block with the "Run" button.

CREATE DATABASE IF NOT EXISTS HALLUCINATION_DB;
CREATE SCHEMA   IF NOT EXISTS HALLUCINATION_DB.PIPELINE;
USE SCHEMA HALLUCINATION_DB.PIPELINE;

CREATE OR REPLACE TABLE CASES (
    case_id INTEGER, case_name VARCHAR, court VARCHAR, country VARCHAR, date VARCHAR, year INTEGER,
    party_using_ai VARCHAR, ai_tool VARCHAR, nature VARCHAR, outcome VARCHAR, monetary_penalty VARCHAR);

CREATE OR REPLACE TABLE CITATIONS (
    case_id INTEGER, source_file VARCHAR, citation VARCHAR, status_code INTEGER, status_label VARCHAR,
    citation_type VARCHAR, matched_case_name VARCHAR);

CREATE OR REPLACE TABLE FLAGS (
    case_id INTEGER, citation VARCHAR, is_wl_lexis INTEGER, flag_llama INTEGER, flag_rule INTEGER, flag_both INTEGER,
    cases_citing INTEGER, flag_final INTEGER);

CREATE OR REPLACE TABLE EXTRACTED (
    case_id INTEGER, pred_ai_tool VARCHAR, pred_monetary_penalty VARCHAR, pred_types VARCHAR, pred_sanction VARCHAR);

-- Now load each CSV: in the left sidebar open Data > Databases > HALLUCINATION_DB > PIPELINE > Tables > (table name),
-- click "+" (or "Load Data"), choose the matching CSV from databricks_upload/, pick "Delimited Files (CSV)",
-- set "Header: Skip first line" and "Field optionally enclosed by: Double quotes", then Load.
-- Check afterwards:
SELECT 'CASES' t, COUNT(*) n FROM CASES UNION ALL SELECT 'CITATIONS', COUNT(*) FROM CITATIONS
UNION ALL SELECT 'FLAGS', COUNT(*) FROM FLAGS UNION ALL SELECT 'EXTRACTED', COUNT(*) FROM EXTRACTED;
-- expected: 852, 15271, 5280, 756
