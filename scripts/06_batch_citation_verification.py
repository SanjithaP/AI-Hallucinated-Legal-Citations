r"""
Step 6: Batch citation verification across every downloaded document.

05_citation_verifier.py proved the approach works on one document at a
time. This script runs it across everything in data/raw_docs/ and saves
the results as data, so you can actually analyze hallucination patterns
across the dataset -- which is the whole point of the project, not just
a demo on one file.

Reads:  data/raw_docs/*
Saves:  data/citations/citation_results.csv    (one row per citation found)
        data/citations/citation_summary.csv    (one row per document)

Requires the same courtlistener_token.txt setup as 05_citation_verifier.py.

## Pacing

The citation-lookup endpoint's quota is 60 *valid citations* per minute
-- not 60 requests. A single document can easily contain 60+ citations
by itself (one test document had 64), so submitting documents back to
back would blow through the quota almost immediately. This script paces
itself based on how many citations the LAST document actually
contained: after a document with N citations, it waits roughly
(N / 60 * 60) seconds, with a floor so it's never instant and a ceiling
so one huge document doesn't stall things for an unreasonable time.

On an actual 429, it respects the response's wait_until (a timestamp)
if present, capped the same way -- it won't sleep for hours.
"""
import csv
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, ".")
from pypdf import PdfReader
import requests

CITATION_LOOKUP_URL = "https://www.courtlistener.com/api/rest/v4/citation-lookup/"
TOKEN_FILE = Path("../courtlistener_token.txt")
RAW_DOCS_DIR = Path("data/raw_docs")
RESULTS_PATH = Path("data/citations/citation_results.csv")
SUMMARY_PATH = Path("data/citations/citation_summary.csv")

MAX_TEXT_CHARS = 64000
# CourtListener documents this as 60 valid citations/minute, but the first
# full run hit repeated 429s even while pacing to that number -- actual
# enforcement seems stricter than advertised (likely a sliding window
# rather than a clean per-minute reset). Padding the effective rate down
# to 40/min and raising the floor delay gives real headroom instead of
# pacing right up against the documented limit.
CITATIONS_PER_MINUTE = 40
MIN_DELAY = 15.0    # never hammer the endpoint even after a tiny document
MAX_DELAY = 120.0   # never stall this long waiting out one huge document
MAX_ACCEPTABLE_WAIT = 200.0  # same philosophy as 05: don't sleep out a huge 429 wait
# (raised from 120 -> 200: resuming right after a run that ended in
# repeated 429s hit a 147s wait on the very first request, meaning the
# previous window hadn't cleared yet -- 200s gives room to actually wait
# that out once instead of bailing on an only-slightly-too-long wait.)

# Two real runs both died on a 429 after roughly 40-60 documents, with the
# server's own wait_until growing from 147s to 893s (~15 min) between the
# two -- that's not a per-minute citation quota being retriggered, that's
# a longer-window (likely hourly) request quota on the account tier
# getting progressively more exhausted. Pacing to the documented 60
# citations/min doesn't touch this at all, since it's a per-REQUEST cap,
# not per-citation. So: self-throttle requests themselves against a
# conservative hourly ceiling, proactively, instead of only reacting
# after the server already says no.
MAX_REQUESTS_PER_HOUR = 40
REQUEST_WINDOW_SECONDS = 3600.0
_request_timestamps: list[float] = []


def wait_for_request_slot() -> None:
    """Block until sending another request would keep us under
    MAX_REQUESTS_PER_HOUR within the trailing hour."""
    now = time.time()
    cutoff = now - REQUEST_WINDOW_SECONDS
    while _request_timestamps and _request_timestamps[0] < cutoff:
        _request_timestamps.pop(0)
    if len(_request_timestamps) >= MAX_REQUESTS_PER_HOUR:
        wait = _request_timestamps[0] + REQUEST_WINDOW_SECONDS - now
        if wait > 0:
            print(f"  [throttle] at {MAX_REQUESTS_PER_HOUR} requests in the last hour, "
                  f"waiting {wait:.0f}s for a slot")
            time.sleep(wait)
    _request_timestamps.append(time.time())


def load_token() -> str | None:
    if TOKEN_FILE.exists():
        token = TOKEN_FILE.read_text(encoding="utf-8").strip()
        if token:
            return token
    return None


def extract_text(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        try:
            reader = PdfReader(str(path))
            raw = "\n".join(page.extract_text() or "" for page in reader.pages)
        except Exception as e:
            print(f"  [warn] failed to read PDF {path.name}: {e}")
            return ""
    else:
        raw = path.read_text(encoding="utf-8", errors="ignore")
    return raw.strip()


class QuotaExhausted(Exception):
    pass


def lookup_citations(text: str, headers: dict, retries_left: int = 3, network_retries_left: int = 3) -> list[dict]:
    wait_for_request_slot()
    try:
        resp = requests.post(
            CITATION_LOOKUP_URL,
            data={"text": text},
            headers=headers,
            timeout=60,
        )
    except requests.exceptions.RequestException as e:
        # Plain network hiccup (read timeout, dropped connection, DNS
        # blip) -- not a quota issue, so don't give up the whole run
        # over it. Document 39 of one real run crashed the script
        # entirely on a bare ReadTimeout; this retries a few times with
        # a short backoff before finally giving up on this document.
        if network_retries_left <= 0:
            print(f"  [warn] network error after retries, skipping this document: {e}")
            return []
        print(f"  [warn] network error ({e}), retrying ({network_retries_left} left)")
        time.sleep(10.0)
        return lookup_citations(text, headers, retries_left=retries_left,
                                 network_retries_left=network_retries_left - 1)

    if resp.status_code == 401:
        raise QuotaExhausted("HTTP 401 Unauthorized -- token missing or invalid.")

    if resp.status_code == 429:
        if retries_left <= 0:
            raise QuotaExhausted("429 repeatedly after retries -- stopping.")
        body = {}
        try:
            body = resp.json()
        except ValueError:
            pass
        wait_until = body.get("wait_until")
        wait = None
        if wait_until:
            try:
                target = datetime.fromisoformat(wait_until.replace("Z", "+00:00"))
                wait = max(0.0, (target - datetime.now(timezone.utc)).total_seconds())
            except ValueError:
                pass
        if wait is None:
            # wait_until wasn't in the body (or didn't parse) -- try the
            # standard Retry-After header before falling back to a fixed
            # guess. The first full run kept hitting this fallback and
            # still failing after 3 fixed-length waits, which suggests
            # the fixed guess wasn't actually long enough.
            retry_after = resp.headers.get("Retry-After")
            if retry_after:
                try:
                    wait = float(retry_after)
                except ValueError:
                    wait = MAX_DELAY
            else:
                wait = MAX_DELAY
        if wait > MAX_ACCEPTABLE_WAIT:
            raise QuotaExhausted(f"429 with a {wait:.0f}s wait -- stopping rather than sleeping it out.")
        print(f"  [warn] 429, waiting {wait:.0f}s ({retries_left} retries left)")
        time.sleep(wait)
        return lookup_citations(text, headers, retries_left=retries_left - 1, network_retries_left=network_retries_left)

    if resp.status_code not in (200, 300):
        print(f"  [warn] HTTP {resp.status_code}: {resp.text[:200]}")
        return []

    try:
        results = resp.json()
    except ValueError:
        print("  [warn] couldn't parse JSON response")
        return []

    return results if isinstance(results, list) else [results]


RESULT_FIELDS = ["source_file", "citation", "status", "case_name", "error_message"]
SUMMARY_FIELDS = ["source_file", "total_citations", "found", "not_found", "ambiguous", "other", "note"]


def already_processed() -> set[str]:
    """Documents already in the summary file, so a re-run resumes instead
    of re-spending API quota on documents already done."""
    if not SUMMARY_PATH.exists():
        return set()
    with open(SUMMARY_PATH, encoding="utf-8") as f:
        return {row["source_file"] for row in csv.DictReader(f)}


def main():
    token = load_token()
    if not token:
        print(f"No API token found at {TOKEN_FILE.resolve()}.")
        print("See 05_citation_verifier.py's docstring for setup steps.")
        sys.exit(1)

    headers = {
        "User-Agent": "Mozilla/5.0 (research project; Sanjitha Praveen, Binghamton University)",
        "Authorization": f"Token {token}",
    }

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    files = sorted(RAW_DOCS_DIR.glob("*"))

    done = already_processed()
    remaining = [p for p in files if p.name not in done]
    if done:
        print(f"Resuming: {len(done)}/{len(files)} documents already processed, {len(remaining)} left.\n")
    else:
        print(f"Found {len(files)} downloaded documents.\n")

    # Write incrementally (and flush after every document) instead of
    # buffering everything in memory, so an interrupted run (Ctrl+C,
    # closed laptop, lost connection) keeps whatever it already finished,
    # and a re-run picks up where it left off via already_processed().
    results_is_new = not RESULTS_PATH.exists()
    summary_is_new = not SUMMARY_PATH.exists()
    results_f = open(RESULTS_PATH, "a", newline="", encoding="utf-8")
    summary_f = open(SUMMARY_PATH, "a", newline="", encoding="utf-8")
    results_writer = csv.DictWriter(results_f, fieldnames=RESULT_FIELDS)
    summary_writer = csv.DictWriter(summary_f, fieldnames=SUMMARY_FIELDS)
    if results_is_new:
        results_writer.writeheader()
    if summary_is_new:
        summary_writer.writeheader()

    processed_count = 0
    try:
        for i, path in enumerate(remaining, 1):
            print(f"[{i}/{len(remaining)}] {path.name}")
            text = extract_text(path)
            if not text.strip():
                summary_writer.writerow({"source_file": path.name, "total_citations": 0,
                                          "found": 0, "not_found": 0, "ambiguous": 0,
                                          "other": 0, "note": "no extractable text"})
                summary_f.flush()
                processed_count += 1
                continue

            if len(text) > MAX_TEXT_CHARS:
                text = text[:MAX_TEXT_CHARS]

            try:
                items = lookup_citations(text, headers)
            except QuotaExhausted as e:
                print(f"\n[stopped] {e}")
                print(f"Processed {processed_count}/{len(remaining)} remaining documents before stopping.")
                print("Results so far are already saved. Re-run this script later to resume.")
                return

            found = not_found = ambiguous = other = 0
            for item in items:
                status = item.get("status")
                citation = item.get("citation", "")
                case_name = ""
                if status == 200:
                    found += 1
                    clusters = item.get("clusters") or []
                    if clusters:
                        c = clusters[0]
                        case_name = c.get("case_name") or c.get("caseName") or c.get("case_name_short") or ""
                elif status == 404:
                    not_found += 1
                elif status == 300:
                    ambiguous += 1
                else:
                    other += 1

                results_writer.writerow({
                    "source_file": path.name,
                    "citation": citation,
                    "status": status,
                    "case_name": case_name,
                    "error_message": item.get("error_message", ""),
                })
            results_f.flush()

            summary_writer.writerow({
                "source_file": path.name,
                "total_citations": len(items),
                "found": found,
                "not_found": not_found,
                "ambiguous": ambiguous,
                "other": other,
                "note": "",
            })
            summary_f.flush()
            processed_count += 1
            print(f"  {len(items)} citations: {found} found, {not_found} not found, {ambiguous} ambiguous")

            # Pace based on how many citations THIS document used, since the
            # quota is per-citation, not per-request.
            delay = min(MAX_DELAY, max(MIN_DELAY, (len(items) / CITATIONS_PER_MINUTE) * 60))
            time.sleep(delay)
    except KeyboardInterrupt:
        print(f"\n[interrupted] Processed {processed_count}/{len(remaining)} remaining documents before stopping.")
        print("Results so far are already saved. Re-run this script later to resume.")
    finally:
        results_f.close()
        summary_f.close()

    print(f"\nDone. {processed_count} documents processed this run.")
    print(f"Results: {RESULTS_PATH}")
    print(f"Summary: {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
