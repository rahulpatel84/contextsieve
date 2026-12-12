"""Build and verify benchmarks/datasets/multiformat_qa.json.

Every gold evidence span below was copied verbatim from the canonical text that ContextSieve
ingestion produces for the corpus file. This script re-ingests the corpus, verifies that each
span occurs in that text (whitespace-normalised, case-insensitive), records its character
offset, and maps it to the section (node) that contains it, giving required_sections.
It exits non-zero if any span is missing, so the dataset cannot silently drift.
"""

from __future__ import annotations

import json
import sys

from bench_common import DATASET, WORK, ingest_corpus, make_engine, manifest, norm, norm_with_map

# (qid, corpus doc key, question, [gold spans], expected fact)
# One span = factual single-section query; two spans in different sections = multi-section query.
Q = [
    # ---- short (< 1,200 tokens) ----
    ("q01", "twelve-factor-config", "Where does a twelve-factor app store its config?", ["The twelve-factor app stores config in"], "In environment variables"),
    ("q02", "twelve-factor-config", "What is the litmus test for whether config has been correctly factored out of the code?", ["whether the codebase could be made open source at any moment, without compromising any credentials"], "Whether the codebase could be open-sourced without compromising credentials"),
    ("q03", "twelve-factor-config", "Why does grouping config into named environments not scale?", ["resulting in a combinatorial explosion of config which makes managing deploys of the app very brittle"], "It causes a combinatorial explosion of config and brittle deploys"),
    ("q04", "twelve-factor-config", "Does config include internal application config such as Rails routes?", ["This type of config does not vary between deploys, and so is best done in the code."], "No; it does not vary between deploys and belongs in the code"),
    ("q05", "sqlite-in-memory-databases", "What happens if two connections each open the filename :memory:?", ["will create two independent in-memory databases"], "Two independent in-memory databases are created"),
    ("q06", "sqlite-in-memory-databases", "How can two connections share the same in-memory database?", ["rc = sqlite3_open(\"file::memory:?cache=shared\", &db);"], "Open file::memory:?cache=shared as a URI filename"),
    ("q07", "sqlite-in-memory-databases", "What is the sole difference between a :memory: database and a temporary database?", ["parts of a temporary database might be flushed to disk"], "Parts of a temporary database may be flushed to disk"),
    ("q08", "sqlite-in-memory-databases", "How is a temporary database created, and which query parameter creates a named in-memory database?", ["is an empty string, then a new temporary file is created to hold", "the mode=memory query parameter can"], "Pass an empty filename; use mode=memory with a URI filename"),
    ("q09", "govuk-company-tax-returns", "What is the deadline for filing a Company Tax Return?", ["The deadline for your tax return is 12 months after the end of the accounting period it covers"], "12 months after the end of the accounting period"),
    ("q10", "govuk-company-tax-returns", "When is the Corporation Tax bill usually due?", ["It’s usually 9 months and one day after the end of the accounting period"], "9 months and one day after the end of the accounting period"),
    ("q11", "govuk-company-tax-returns", "What is the penalty for filing one day late?", ["1 day | £200"], "£200"),
    ("q12", "govuk-company-tax-returns", "What happens to the £200 penalties if a return is late 3 times in a row?", ["the £200 penalties are increased to £1000 each"], "They increase to £1000 each"),
    ("q13", "govuk-company-tax-returns", "Can you appeal a tax determination, and what must you do before appealing a late filing penalty?", ["This is called a ‘tax determination’. You cannot appeal against it.", "You must file your Company Tax Return before appealing your late filing penalty."], "No; file the Company Tax Return first"),
    ("q14", "pep-0020-zen-of-python", "How many aphorisms does the Zen of Python have, and how many are written down?", ["into 20 aphorisms, only 19 of which have been written down"], "20 aphorisms, 19 written down"),
    ("q15", "pep-0020-zen-of-python", "How do you show the Zen of Python as an Easter egg?", [">>> import this"], "import this"),
    ("q16", "pep-0020-zen-of-python", "Under what thread was the Zen of Python originally posted?", ["under a thread called “The Way of Python”"], "The Way of Python"),
    ("q17", "pep-0020-zen-of-python", "Who channels the guiding principles, and what does the Zen say about errors?", ["Tim Peters succinctly channels", "Errors should never pass silently."], "Tim Peters; errors should never pass silently"),
    # ---- medium (2,000 - 6,000 tokens) ----
    ("q18", "semver-2.0.0", "Which version number is incremented for backward compatible bug fixes?", ["PATCH version when you make backward compatible bug fixes"], "PATCH"),
    ("q19", "semver-2.0.0", "What is the simplest starting version for initial development?", ["start your initial development release at 0.1.0"], "0.1.0"),
    ("q20", "semver-2.0.0", "Is v1.2.3 a semantic version?", ["No, \"v1.2.3\" is not a semantic version"], "No"),
    ("q21", "semver-2.0.0", "Does SemVer limit the size of the version string?", ["A 255 character version string is probably an overkill"], "No, but 255 characters is probably overkill"),
    ("q22", "semver-2.0.0", "Is build metadata considered when determining version precedence?", ["Build metadata MUST be ignored when determining"], "No, it must be ignored"),
    ("q23", "semver-2.0.0", "Who originally authored the Semantic Versioning specification?", ["The Semantic Versioning specification was originally authored by"], "Tom Preston-Werner"),
    ("q24", "semver-2.0.0", "What should you do after accidentally releasing a breaking change as a minor version, and when must the minor version be incremented for deprecations?", ["release a new patch version that corrects the problem and restores backward compatibility", "incremented if any public API functionality is marked as deprecated"], "Release a corrective patch; increment minor when functionality is deprecated"),
    ("q25", "conventional-commits-1.0.0", "Which SemVer release does a fix commit correspond to?", ["`fix` type commits should be translated to `PATCH` releases"], "PATCH"),
    ("q26", "conventional-commits-1.0.0", "Should commit types be uppercase or lowercase?", ["Any casing may be used, but it's best to be consistent."], "Any casing, consistently"),
    ("q27", "conventional-commits-1.0.0", "What should you do if a commit conforms to more than one type?", ["Go back and make multiple commits whenever possible."], "Make multiple commits"),
    ("q28", "conventional-commits-1.0.0", "How should a wrong commit type be fixed before merging or releasing?", ["we recommend using `git rebase -i` to edit the commit history"], "git rebase -i"),
    ("q29", "conventional-commits-1.0.0", "What must a footer token use in place of whitespace?", ["A footer's token MUST use `-` in place of whitespace characters"], "A hyphen"),
    ("q30", "conventional-commits-1.0.0", "Which type is recommended for reverts, and what is the example commit message with a scope?", ["One recommendation is to use the `revert` type", "feat(lang): add Polish language"], "revert; feat(lang): add Polish language"),
    ("q31", "govuk-running-a-limited-company", "How much does it cost to file a confirmation statement online and by post?", ["It costs £50 to file your confirmation statement online, and £110 by post."], "£50 online, £110 by post"),
    ("q32", "govuk-running-a-limited-company", "Above what amount may shareholders have to pay Income Tax on dividends?", ["shareholders may have to pay Income Tax if they’re over £500"], "£500"),
    ("q33", "govuk-running-a-limited-company", "What shareholding makes someone a person with significant control?", ["has more than 25% shares or voting rights in your company"], "More than 25% of shares or voting rights"),
    ("q34", "govuk-running-a-limited-company", "How long must company records be kept?", ["You must keep records for 6 years from the end of the last company financial year they relate to"], "6 years"),
    ("q35", "govuk-running-a-limited-company", "Do you need to display a company sign at home?", ["If you’re running your business from home, you do not need to display a sign there."], "No"),
    ("q36", "govuk-running-a-limited-company", "What is a directors’ loan, and which director changes must be reported within 14 days?", ["it’s called a ‘directors’ loan’", "directors or their personal details, like their address"], "Money taken out beyond what was put in; changes to directors or their details"),
    ("q37", "sqlite-when-to-use", "What does SQLite compete with?", ["SQLite does not compete with client/server databases. SQLite competes with fopen()."], "fopen()"),
    ("q38", "sqlite-when-to-use", "Below how many hits per day should a website work fine with SQLite?", ["any site that gets fewer than 100K hits/day should work fine with SQLite"], "100K hits/day"),
    ("q39", "sqlite-when-to-use", "What is the maximum size of an SQLite database?", ["An SQLite database is limited in size to 281 terabytes"], "281 terabytes"),
    ("q40", "sqlite-when-to-use", "How many writers does SQLite allow at once?", ["it will only allow one writer at any instant in time"], "One"),
    ("q41", "sqlite-when-to-use", "How many SQL statements per webpage does the SQLite website use?", ["Dynamic content uses about 200 SQL statements per webpage"], "About 200"),
    ("q42", "sqlite-when-to-use", "Why does SQLite suit embedded devices, and what does the checklist say if data is separated from the application by a network?", ["Because an SQLite database requires no administration", "Is the data separated from the application by a network? → choose client/server"], "No administration needed; choose client/server"),
    ("q43", "pep-0257-docstrings", "What is a docstring?", ["A docstring is a string literal that occurs as the first statement in a module, function, class, or method definition"], "A string literal that is the first statement of a module, function, class or method"),
    ("q44", "pep-0257-docstrings", "Why are triple quotes used for one-line docstrings?", ["Triple quotes are used even though the string fits on one line"], "Triple quotes even on one line, making it easy to expand later"),
    ("q45", "pep-0257-docstrings", "What do multi-line docstrings consist of?", ["consist of a summary line just like a one-line docstring, followed by a blank line, followed by a more elaborate description"], "Summary line, blank line, elaborate description"),
    ("q46", "pep-0257-docstrings", "How much indentation do docstring processing tools strip?", ["equal to the minimum indentation of all non-blank lines after the first line"], "The minimum indentation of non-blank lines after the first"),
    ("q47", "pep-0257-docstrings", "Where does the Specification text come from, and what is the aim of the PEP?", ["The “Specification” text comes mostly verbatim from PEP 8", "The aim of this PEP is to standardize the high-level structure of docstrings"], "Mostly verbatim from PEP 8; standardise docstring structure"),
    ("q48", "pep-0518-build-requirements", "In which file are build system dependencies stored?", ["will be stored in a file named pyproject.toml that is written in the TOML format"], "pyproject.toml"),
    ("q49", "pep-0518-build-requirements", "Which key is mandatory in the build-system table?", ["Initially only one key of the table will be valid and is mandatory for the table: requires"], "requires"),
    ("q50", "pep-0518-build-requirements", "Where would the flit tool store its configuration?", ["the flit tool would store its configuration in [tool.flit]"], "[tool.flit]"),
    ("q51", "pep-0518-build-requirements", "How many pages is the YAML specification if printed?", ["86 pages if printed on letter-sized paper"], "86 pages"),
    ("q52", "pep-0518-build-requirements", "Which alternative name was proposed for the build-system table?", ["Another name proposed for the [build-system] table was [build]."], "[build]"),
    ("q53", "pep-0518-build-requirements", "What was the most reasonable alternative file name, and what happened to JSON as a format?", ["pysettings.toml : Most reasonable alternative.", "The JSON format [6] was initially considered but quickly rejected."], "pysettings.toml; JSON was quickly rejected"),
    # ---- long (>= 8,000 tokens) ----
    ("q54", "pep-0008-style-guide", "How many spaces should be used per indentation level?", ["Use 4 spaces per indentation level."], "4 spaces"),
    ("q55", "pep-0008-style-guide", "What is the maximum line length for code?", ["Limit all lines to a maximum of 79 characters."], "79 characters"),
    ("q56", "pep-0008-style-guide", "What line length applies to docstrings and comments?", ["the line length should be limited to 72 characters"], "72 characters"),
    ("q57", "pep-0008-style-guide", "How many blank lines surround top-level function and class definitions?", ["Surround top-level function and class definitions with two blank lines."], "Two"),
    ("q58", "pep-0008-style-guide", "Which single-character variable names should never be used?", ["Never use the characters ‘l’ (lowercase letter el), ‘O’ (uppercase letter oh), or ‘I’ (uppercase letter eye)"], "l, O and I"),
    ("q59", "pep-0008-style-guide", "What suffix should exception names use?", ["you should use the suffix “Error” on your exception names"], "Error"),
    ("q60", "pep-0008-style-guide", "Which encoding should core Python code use, and how far should inline comments be from the statement?", ["Code in the core Python distribution should always use UTF-8", "Inline comments should be separated by at least two spaces from the statement."], "UTF-8; at least two spaces"),
    ("q61", "sqlite-atomic-commit", "What is the smallest unit of disk that can be modified?", ["It is not possible to modify any part of the disk smaller than a sector."], "A sector"),
    ("q62", "sqlite-atomic-commit", "At what instant does a single-file transaction commit?", ["This is the instant where the transaction commits."], "When the rollback journal is deleted"),
    ("q63", "sqlite-atomic-commit", "Which SQLite version added Exclusive Access Mode?", ["SQLite version 3.3.14 adds the concept of"], "3.3.14"),
    ("q64", "sqlite-atomic-commit", "Which system calls does SQLite use to flush buffers to disk?", ["SQLite uses the fsync() system call on Unix and the FlushFileBuffers() system call on w32"], "fsync() on Unix, FlushFileBuffers() on w32"),
    ("q65", "sqlite-atomic-commit", "What are SQLite's simulated power-loss tests called?", ["We call these the \"crash tests\"."], "Crash tests"),
    ("q66", "sqlite-atomic-commit", "Which lock does SQLite obtain before making changes to the database?", ["SQLite first obtains a \"reserved\" lock on the database file"], "A reserved lock"),
    ("q67", "sqlite-atomic-commit", "Where is the super-journal pathname recorded, and when does a multi-file transaction commit?", ["record the full pathname of the super-journal file in the header of every rollback journal", "This is the point where the multi-file transaction commits."], "In every rollback journal header; when the super-journal is deleted"),
    ("q68", "hmrc-vat-notice-700-22", "Which 2018 regulations does the notice provide information on?", ["The Value Added Tax (Amendment) Regulations 2018 (SI 2018 No. 261)"], "SI 2018 No. 261"),
    ("q69", "hmrc-vat-notice-700-22", "How must information be submitted to HMRC?", ["The submission of information to HMRC must always be through an API."], "Always through an API"),
    ("q70", "hmrc-vat-notice-700-22", "What is bridging software?", ["This is a digital tool that incorporates the relevant Making Tax Digital APIs needed to connect accounting software to HMRC systems."], "A digital tool with the MTD APIs connecting accounting software to HMRC"),
    ("q71", "hmrc-vat-notice-700-22", "What must a business using a retail scheme keep a digital record of?", ["you must keep a digital record of your daily gross takings (DGT)"], "Daily gross takings"),
    ("q72", "hmrc-vat-notice-700-22", "How much VAT is due on the £3 meal deal example?", ["The apportionment shows that the VAT due is 30p."], "30p"),
    ("q73", "hmrc-vat-notice-700-22", "Under which Act is HMRC a Data Controller?", ["HMRC is a Data Controller under the Data Protection Act 2018."], "Data Protection Act 2018"),
    ("q74", "hmrc-vat-notice-700-22", "Which designatory data must be kept digitally, and what must be recorded for each supply received?", ["the address of your principal place of business", "amount of input tax that you’ll claim"], "Business name, principal place of business, VAT number, schemes; tax point, value and input tax claimed"),
    ("q75", "hmrc-vat-notice-700-22", "What error value forced method 2 in the error-correction example, and what does Making Tax Digital require of VAT-registered businesses?", ["The total value of the error is £65,000", "requires all VAT-registered businesses to keep records digitally and file their VAT Returns using software"], "£65,000; digital records and software-filed returns"),
    ("q76", "pep-0572-assignment-expressions", "What notation does PEP 572 introduce?", ["assign to variables within an expression using the notation NAME := expr"], "NAME := expr"),
    ("q77", "pep-0572-assignment-expressions", "Is augmented assignment supported by assignment expressions?", ["Augmented assignment is not supported"], "No"),
    ("q78", "pep-0572-assignment-expressions", "Where are unparenthesized assignment expressions prohibited?", ["Unparenthesized assignment expressions are prohibited at the top level of an expression statement."], "At the top level of an expression statement"),
    ("q79", "pep-0572-assignment-expressions", "Whom do the authors thank for considerable contributions?", ["The authors wish to thank Alyssa Coghlan and Steven D’Aprano"], "Alyssa Coghlan and Steven D'Aprano"),
    ("q80", "pep-0572-assignment-expressions", "Why was the EXPR as NAME spelling rejected?", ["Since EXPR as NAME already has meaning in import, except and with statements"], "It already has meaning in import, except and with"),
    ("q81", "pep-0572-assignment-expressions", "Which Python version does PEP 572 target?", ["before Python 3.8 was released"], "Python 3.8"),
    ("q82", "pep-0572-assignment-expressions", "Does PEP 572 change scoping semantics, and what kind of lines does Tim Peters dislike?", ["nothing about Python’s scoping semantics is changed", "I dislike “busy” lines of code"], "No; busy lines of code"),
]

# 10 sessions x 5 turns on medium/long documents.
SESSIONS = [
    ("s01", "semver-2.0.0", ["q18", "q19", "q22", "q21", "q24"]),
    ("s02", "conventional-commits-1.0.0", ["q25", "q26", "q27", "q29", "q30"]),
    ("s03", "govuk-running-a-limited-company", ["q31", "q32", "q33", "q34", "q36"]),
    ("s04", "sqlite-when-to-use", ["q37", "q38", "q39", "q40", "q42"]),
    ("s05", "pep-0257-docstrings", ["q43", "q44", "q45", "q46", "q47"]),
    ("s06", "pep-0518-build-requirements", ["q48", "q49", "q50", "q51", "q53"]),
    ("s07", "pep-0008-style-guide", ["q54", "q55", "q57", "q58", "q60"]),
    ("s08", "sqlite-atomic-commit", ["q61", "q66", "q62", "q63", "q67"]),
    ("s09", "hmrc-vat-notice-700-22", ["q68", "q69", "q70", "q71", "q74"]),
    ("s10", "pep-0572-assignment-expressions", ["q76", "q77", "q78", "q80", "q82"]),
]


def bucket(tokens: int) -> str:
    if tokens < 1200:
        return "short"
    if 2000 <= tokens <= 6000:
        return "medium"
    if tokens >= 8000:
        return "long"
    return "unbucketed"


def main() -> int:
    WORK.mkdir(parents=True, exist_ok=True)
    eng = make_engine(WORK / "dataset_build.db")
    ids = ingest_corpus(eng)
    man = {m["doc_id"]: m for m in manifest()}
    docs = {}
    for key, did in ids.items():
        d = eng.get_document(did)
        text = eng.get_text(did)
        nodes = eng.nodes(did)
        docs[key] = (d, text, nodes)
    errors = []
    queries = []
    for qid, key, question, spans, fact in Q:
        d, text, nodes = docs[key]
        ntext, nmap = norm_with_map(text)
        gold = []
        for sp in spans:
            pos = ntext.find(norm(sp))
            if pos < 0:
                errors.append(f"{qid}: span not found in {key}: {sp!r}")
                continue
            if ntext.find(norm(sp), pos + 1) >= 0:
                pass  # repeated occurrences are fine; the first is recorded
            start = nmap[pos]
            cands = [n for n in nodes if n["char_start"] <= start < n["char_end"]]
            node = min(cands, key=lambda n: n["char_end"] - n["char_start"]) if cands else None
            gold.append({"text": sp, "char_start": start, "node_id": node["node_id"] if node else None,
                         "heading": node["heading"] if node else None})
        req = []
        for g in gold:
            if g["node_id"] and g["node_id"] not in req:
                req.append(g["node_id"])
        qtype = "multi_section" if len(spans) > 1 else "factual"
        if qtype == "multi_section" and len(req) < 2:
            errors.append(f"{qid}: multi-section spans fall in one section {req}")
        queries.append({
            "id": qid, "doc_id": key, "cs_doc_id": d["doc_id"], "format": man[key]["format"],
            "length_bucket": bucket(d["tokens"]), "doc_tokens": d["tokens"], "type": qtype,
            "question": question, "gold_evidence_spans": gold, "required_sections": req,
            "expected_fact": fact, "domain": man[key].get("domain"),
        })
    qmap = {q["id"]: q for q in queries}
    sessions = []
    for sid, key, turns in SESSIONS:
        for t in turns:
            if qmap[t]["doc_id"] != key:
                errors.append(f"{sid}: {t} is not on {key}")
        sessions.append({"id": sid, "doc_id": key, "length_bucket": qmap[turns[0]]["length_bucket"], "turns": turns})
    buckets = {}
    for key, (d, _, _) in docs.items():
        buckets[key] = {"tokens": d["tokens"], "bucket": bucket(d["tokens"]), "format": man[key]["format"],
                        "nodes": len(docs[key][2])}
        if bucket(d["tokens"]) == "unbucketed":
            errors.append(f"{key}: {d['tokens']} tokens is outside every bucket")
    if errors:
        print("\n".join(errors))
        return 1
    out = {
        "name": "multiformat_qa", "version": 2,
        "description": "Curated factual and multi-section questions over a 14-document, 4-format, 6-domain corpus of independent, openly licensed documents (see corpus/manifest.json). "
                       "Gold spans are verbatim substrings of the canonical ingested text (verified by build_dataset.py).",
        "tokenizer": "tiktoken cl100k_base",
        "buckets": {"short": "<1200 tokens", "medium": "2000-6000 tokens", "long": ">=8000 tokens"},
        "documents": buckets, "queries": queries, "sessions": sessions,
    }
    DATASET.parent.mkdir(parents=True, exist_ok=True)
    DATASET.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    n_multi = sum(1 for q in queries if q["type"] == "multi_section")
    print(f"ok: {len(queries)} queries ({n_multi} multi-section), {len(sessions)} sessions x 5 = {5*len(sessions)} turns")
    from collections import Counter
    print("by bucket", Counter(q["length_bucket"] for q in queries), "by format", Counter(q["format"] for q in queries))
    return 0


if __name__ == "__main__":
    sys.exit(main())
