-- Analysis queries (Snowflake / standard SQL). Run after the four tables are loaded.
USE SCHEMA HALLUCINATION_DB.PIPELINE;

-- Q1. Found rate by citation type. WL/Lexis numbers are not in CourtListener, so they are separated.
SELECT citation_type,
       COUNT(*) AS citations,
       SUM(CASE WHEN status_label = 'FOUND'     THEN 1 ELSE 0 END) AS found,
       SUM(CASE WHEN status_label = 'NOT_FOUND' THEN 1 ELSE 0 END) AS not_found,
       SUM(CASE WHEN status_label = 'AMBIGUOUS' THEN 1 ELSE 0 END) AS ambiguous,
       ROUND(SUM(CASE WHEN status_label = 'FOUND' THEN 1 ELSE 0 END) / COUNT(*), 3) AS found_rate
FROM CITATIONS
GROUP BY citation_type;

-- Q2. Per-document summary (US cases, reporter citations only), with flagger totals, via CTEs and joins.
WITH rep AS (
    SELECT case_id, COUNT(*) AS reporter_citations,
           SUM(CASE WHEN status_label = 'NOT_FOUND' THEN 1 ELSE 0 END) AS not_found
    FROM CITATIONS WHERE citation_type = 'REPORTER' GROUP BY case_id),
fl AS (
    SELECT case_id, SUM(flag_llama) AS llama_flags, SUM(flag_rule) AS rule_flags, SUM(flag_both) AS both_flags
    FROM FLAGS GROUP BY case_id)
SELECT c.case_id, c.case_name, c.party_using_ai,
       COALESCE(rep.reporter_citations, 0) AS reporter_citations,
       COALESCE(rep.not_found, 0)          AS not_found,
       ROUND(COALESCE(rep.not_found, 0) / NULLIF(rep.reporter_citations, 0), 3) AS not_found_rate,
       COALESCE(fl.llama_flags, 0)         AS llama_flags
FROM CASES c
LEFT JOIN rep ON rep.case_id = c.case_id
LEFT JOIN fl  ON fl.case_id  = c.case_id
WHERE c.country = 'USA'
ORDER BY llama_flags DESC
LIMIT 10;

-- Q3. Party type: citations, not-found rate and flags per case (US cases only, because CourtListener is US-only).
WITH doc AS (
    SELECT c.case_id, c.party_using_ai,
           COUNT(ci.citation) AS reporter_citations,
           SUM(CASE WHEN ci.status_label = 'NOT_FOUND' THEN 1 ELSE 0 END) AS not_found
    FROM CASES c
    LEFT JOIN CITATIONS ci ON ci.case_id = c.case_id AND ci.citation_type = 'REPORTER'
    WHERE c.country = 'USA'
    GROUP BY c.case_id, c.party_using_ai),
fl AS (SELECT case_id, SUM(flag_llama) AS llama_flags FROM FLAGS GROUP BY case_id)
SELECT doc.party_using_ai,
       COUNT(*) AS cases,
       SUM(doc.reporter_citations) AS reporter_citations,
       ROUND(SUM(doc.not_found) / NULLIF(SUM(doc.reporter_citations), 0), 3) AS not_found_rate,
       ROUND(SUM(COALESCE(fl.llama_flags, 0)) / COUNT(*), 2) AS flags_per_case
FROM doc LEFT JOIN fl ON fl.case_id = doc.case_id
GROUP BY doc.party_using_ai
ORDER BY cases DESC;

-- Q4. Window function: top 3 documents by flags within each country.
WITH fl AS (SELECT case_id, SUM(flag_llama) AS llama_flags FROM FLAGS GROUP BY case_id),
ranked AS (
    SELECT c.country, c.case_name, COALESCE(fl.llama_flags, 0) AS llama_flags,
           ROW_NUMBER() OVER (PARTITION BY c.country ORDER BY COALESCE(fl.llama_flags, 0) DESC, c.case_name) AS rnk
    FROM CASES c LEFT JOIN fl ON fl.case_id = c.case_id)
SELECT * FROM ranked WHERE rnk <= 3 ORDER BY country, rnk;

-- Q5. Do the extracted fields agree with the tracker on whether a monetary penalty exists? (all 756 extracted cases: 75 original test cases + 681 new)
WITH both_pen AS (
    SELECT c.case_id,
           CASE WHEN COALESCE(TRIM(c.monetary_penalty), '') IN ('', '—', '0') THEN 0 ELSE 1 END AS tracker_has,
           CASE WHEN COALESCE(TRIM(CAST(e.pred_monetary_penalty AS VARCHAR)), '') IN ('', '0', '0.0') THEN 0 ELSE 1 END AS pred_has
    FROM EXTRACTED e JOIN CASES c ON c.case_id = e.case_id)
SELECT SUM(CASE WHEN tracker_has = pred_has THEN 1 ELSE 0 END) AS agree,
       COUNT(*) AS cases,
       ROUND(SUM(CASE WHEN tracker_has = pred_has THEN 1 ELSE 0 END) / COUNT(*), 3) AS agreement
FROM both_pen;

-- Q6. Citations with the most repeated appearances across different cases (who cites the same not-found authority?).
SELECT citation, COUNT(DISTINCT case_id) AS cases_citing, MAX(status_label) AS status
FROM CITATIONS
WHERE status_label = 'NOT_FOUND' AND citation_type = 'REPORTER'
GROUP BY citation
HAVING COUNT(DISTINCT case_id) >= 3
ORDER BY cases_citing DESC, citation
LIMIT 15;
