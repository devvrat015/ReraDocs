# Phase 1 PoC — Tesseract OCR baseline and pipeline validation

Measured by actually running the pipeline end to end on the six real
development PDFs (53 pages total) supplied in
`Development Dataset – Share with Devvrat …/documents/`, using the
manifest at the same location. Raw numbers are in
[metrics.json](metrics.json), produced by `evaluation/evaluate.py`. Dates
below use the environment's system clock (2026-12-21).

## Environment constraints that shaped this PoC

This sandbox has **no outbound network access except to
`pypi.org`/`files.pythonhosted.org`** (confirmed: `github.com`,
`sourceforge.net`, `anaconda.org`, `digi.bib.uni-mannheim.de` all time
out; `winget` fails for the same reason). That blocks the official
Windows Tesseract installer and the official `tessdata` language
packs. The pipeline instead uses:

- **`tesserocr`** (PyPI, `tesserocr-2.13.0-cp310-win_amd64`) — a Windows
  wheel that statically links the real libtesseract + leptonica engine.
  This *is* Tesseract OCR, invoked through its C API instead of a
  `tesseract.exe` subprocess.
- **`tessdata` / `tessdata-eng`** (PyPI, published by `asottile`) — repackage
  `osd.traineddata` and `eng.traineddata` as pip-installable data, placed
  under `site.USER_BASE/share/tessdata`.
- **`mar.traineddata`** — no PyPI equivalent exists; fetched directly from
  `github.com/tesseract-ocr/tessdata` into the same directory. github was
  unreachable during the first day of this work (connections timed out
  silently, which looked like a firewall policy) and reachable the next,
  so it was evidently a transient network fault rather than a block.

**The English-only measurements below were taken before Marathi trained
data was available.** They are kept because they are what the OCR
baseline actually looked like without it, and the before/after
difference is itself the most useful result. A "Marathi enabled"
section follows them.

## OCR results (all 6 real PDFs, 53 pages)

| Document | Pages | Native | OCR | Blank | Mean conf | Min–Max conf | Low-conf pages | Total OCR time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| D1 Portia completion/occupancy cert | 1 | 0 | 1 | 0 | 28.0 | 28–28 | 1 | 3.4 s |
| D2 Portia Form 3 | 5 | 0 | 5 | 0 | 88.4 | 87–90 | 0 | 7.7 s |
| D3 Ganga Asmi Form 3 | 14 | 0 | 13 | 1 | 80.9 | 69–89 | 0 | 22.0 s |
| D4 Ganga Asmi sold inventory | 1 | 0 | 1 | 0 | 88.0 | 88–88 | 0 | 1.0 s |
| D5 Rohan Ekam commencement cert | 4 | 0 | 4 | 0 | 24.2 | 16–39 | 4 | 13.8 s |
| D6 Rohan Ekam deviation report | 28 | 0 | 27 | 1 | 87.3 | 78–95 | 0 | 33.3 s |
| **Total / overall mean** | **53** | **0** | **51** | **2** | **~65** (bimodal, see below) | | **5** | **~81.3 s** |

- **0/53 pages had usable native text** — confirms DEV-3's own probe; this
  corpus is OCR-first, not a native-text/OCR mix.
- **Blank-page detection matched DEV-4's independent visual review exactly**:
  D3 physical page 14 and D6 physical page 2, both flagged automatically by
  the ink-ratio heuristic, were the same two pages DEV-4 identified by eye.
- **Mean OCR time per page ≈ 1.0–3.6 s** depending on content density (whole
  pipeline, including render-to-image, Otsu binarization + deskew, and
  Tesseract recognition, on this machine's CPU — no GPU used). End-to-end
  time for all 53 pages (ingest + OCR + rule-based extraction + SQLite
  writes) was **~96 seconds**.
- Confidence is clearly **bimodal, not a smooth distribution**: English-dominant
  documents (D2, D3, D4, D6) land at 80–90 mean confidence; the two
  Marathi-dominant documents (D1, D5) land at 16–39. This is the expected
  signature of a language mismatch, not noisy/unreliable scoring.

## Manual validation (real pixels vs. OCR text)

Automated confidence scores are a triage signal, not proof of correctness
(DEV-4 makes this point explicitly). To check actual accuracy, I rendered
specific pages to images and read them directly, then compared against
the stored OCR text:

**D3 p1 (Form 3, Table A — dense financial table, conf. 82–88):** four
multi-digit amounts were compared character-for-character —
`82,204,010`, `46,245,458`, `119,337,732`, `104,866,508`. **All four were
OCR'd exactly correctly**, including comma placement, despite small
print and a ruled table. Digit-level recognition on clean English scans
is strong.

**D4 p1 (sold/booked inventory table, conf. 88):** carpet-area decimals
— `17238.35`, `17759.74`, `17252.08` — were **all recognized exactly**.
But the table's *other* columns did not survive OCR as usable text:
the "Sold" count column (57, 0, 0) and the "Number of Flat" column (255,
284, 255) are **missing or incomplete** in the OCR output, and the
`TOTAL` row's own numbers (794, 52250.17) are **dropped entirely** — the
OCR text shows only `troraL| |` with nothing captured after it. This is
not a digit-recognition failure; it's cell/row structure collapsing when
a ruled table is flattened to a single text stream, exactly the failure
mode DEV-4 predicted (risk R6, R9). The pipeline's response — keep the
project identity/date fields that are reliably label-anchored, and store
the rest as unstructured `inventory.table_raw_text` evidence with an
explicit warning instead of guessing row/column assignment — is the
documented, deliberate mitigation, not a fix for the underlying OCR
limitation.

**D1 p1 (occupancy letter, conf. 28):** visual inspection confirms the
page is genuinely, almost entirely Devanagari script (headed "पुणे
महानगरपालिका" / "भोगवटा पत्र (भाग-१)") with a handwritten applicant name
and address. English-only OCR on this page is not a borderline case — it
is the wrong language model for ~95% of the page's content, and the low
confidence score correctly reflects that. (This also independently
confirms DEV-3/DEV-4's finding that D1 is content-wise an occupancy
letter, not a completion certificate as its filename/manifest hint
claims — see "conflicting_type_hint" below.)

**D2 Form 3, Estimated/Incurred columns (p3, conf. 87):** the two
side-by-side columns' totals interleaved out of reading order after
binarization — the "Total Cost Incurred" label ended up four lines away
from its own value, with the *other* column's label sitting in between.
A field-specific search-window widening (documented in
`form3.py`) recovered the correct value for this case; it is called out
here because a naive forward-only or small-window label search would
have silently returned nothing, or worse, attached a neighboring field's
number.

Net read: **Tesseract's character-level recognition on clean, English,
printed text in this corpus is good to very good** (every digit checked
was correct); **the real failure modes are structural** (table
cell/column collapse, column interleaving) **and linguistic** (Marathi
content with no Marathi model available), not OCR noise on individual
characters. This is a small, targeted spot-check (2 pages compared in
detail, a 3rd inspected for language), not a statistically powered
benchmark — stated explicitly so it isn't mistaken for one.

## Rule-based extraction results

57 field attempts across the 6 documents' latest runs: **30 found, 22
not_found, 5 ambiguous**. Per-field breakdown is in `metrics.json`'s
sibling query (reproduced in full detail in the fields table via the web
UI or `sqlite3 data/rera.db "select * from fields"`). Highlights:

- **Form 3 financial fields** (`subtotal_land_cost`,
  `subtotal_development_cost`, `estimated_total_cost`,
  `actual_total_cost`, `amount_withdrawn`, `net_withdrawable`, CA
  firm/FRN/membership) were correctly extracted, with page citation and
  an evidence snippet, for both real Form 3 documents (D2, D3) where the
  label text matched a known phrasing. `form3.percent_completion` was
  **not found on either real document** — the label text anchor used
  ("% completion of Construction") did not match either layout's exact
  wording closely enough; this is an honest gap, not a silent guess.
- **`common.rera_id` was correctly `not_found` for D2** (Portia Form 3):
  that document literally prints "Applied For" instead of a registration
  number. The extractor does not substitute the manifest's project ID as
  if it were document-printed content — this is the intended behavior
  from DEV-4 risk R13, verified working, not a gap.
- **A real classification bug was found and fixed during testing**: D4
  (an inventory disclosure) was initially misclassified as `form_3`
  because its body text references "...Form 3 issued by Chartered
  Accountant" in passing. The keyword rule was tightened to the
  hyphenated header form `FORM-3` (how both real Form 3 documents
  actually print it) instead of the bare phrase. This is kept here
  deliberately as evidence of why keyword classification needs this kind
  of scoping, not swept into the code silently.
- **Certificate fields on D1/D5** are mostly `not_found` or `ambiguous`,
  consistent with the Marathi-OCR limitation above. One partial success:
  a certificate reference code (`CC/0129/23`, `BLD/0042/22`) survived on
  D5 because it's printed in Latin characters/digits even inside an
  otherwise-Devanagari page — the regex-based fallback classifier picked
  up the document type from that alone, flagged `ambiguous` rather than
  asserted with confidence.
- **Deviation-report clause rows (D6)**: row anchors (row number, clause
  reference, opening text) were extracted and flagged `ambiguous` by
  design — this PoC does not attempt semantic amendment-state
  reconciliation (struck-through vs. replacement text), which DEV-4
  reserves for a possible future text-LLM step, explicitly out of scope
  here.

## Known limitations

1. ~~**No Marathi OCR.**~~ **Resolved** — `mar.traineddata` was obtained
   and `OCR_LANGUAGE` now selects `eng+mar` automatically whenever it is
   present, falling back to `eng` otherwise (it is not pip-installable
   like eng/osd, so a fresh machine needs the file dropped in). See
   "Marathi enabled" above. D1 still caps at 53 confidence because it is
   largely handwriting and stamps, which no language model fixes.
2. **Table structure is not reconstructed from flattened OCR text.** The
   pipeline deliberately keeps ruled-table bodies as unstructured
   evidence with a warning rather than guessing row/column alignment
   (see D4 finding above). A real table-geometry module (word boxes +
   ruling-line detection, as DEV-4 scoped) is the next step, not built in
   this PoC per the "avoid unnecessary infrastructure" instruction.
3. **Form 3 label coverage is incomplete.** Only the label phrasings
   actually observed in the two real Form 3 documents are covered;
   `percent_completion` and D3's `actual_total_cost` were not found,
   meaning their exact label wording on those pages differs from what's
   currently matched. Extending coverage means sampling more real pages,
   not writing more speculative regexes.
4. **Classification is keyword-based and can be fooled by passing
   mentions** (see the D4/Form-3 case above). It's deliberately simple
   per the task's instruction to avoid LLM-based extraction; a
   production version would need heading-position or layout-aware
   checks, not just phrase presence anywhere on the page.
5. **No deskew/preprocessing ablation was benchmarked.** Preprocessing
   (grayscale + Otsu + bounded deskew) is applied unconditionally; it was
   not A/B tested against raw images on this corpus, so its net effect on
   accuracy (vs. just the reading-order change observed in the D2 case
   above) is not quantified.
6. **Manual validation sample is small** (2 pages compared in full
   detail, 1 inspected for language content) — enough to characterize the
   dominant failure modes, not to produce a defensible accuracy
   percentage. A larger, systematic ground-truth comparison is future
   work if this pipeline proceeds past PoC.

## Marathi enabled (after `mar.traineddata` was obtained)

Switching `OCR_LANGUAGE` to `eng+mar` changed the two Marathi-dominant
certificates substantially, and left the English documents alone:

| Document | eng only | eng+mar |
|---|---|---|
| D5 Rohan commencement cert (4 pages) | 25, 17, 16, 39 | **81, 83, 85, 74** |
| D1 Portia occupancy letter (1 page) | 28 | **53** (handwriting and stamps cap it) |
| D2/D3/D4 English pages (4 sampled) | 87, 81, 88, 87 | 86, 82, 87, 86 — within a point |

Cost: OCR time roughly doubles. Worth it — and on D3's dense per-unit
page it actually recovered 15 more amounts than English alone.

What it unlocked, beyond readability:

- **Content-based classification now works on all six documents.** D1 is
  correctly identified as an *occupancy* certificate from its heading
  "भोगवटा पत्र", contradicting the `completion_certificate` claimed by
  its filename and manifest — the conflict DEV-3/DEV-4 identified by eye,
  now caught automatically and flagged rather than silently accepted.
- **It fixed the misread that the arithmetic check had caught.** The
  Portia net-withdrawable figure now reads `29,92,44,410` — the correct
  value — and that document now passes all 7 consistency checks.

Two problems the Marathi text exposed, both fixed:

- Python's `\d` matches Unicode digits, so Devanagari numerals in the
  statute reference "कलम ४४/४५/५८" were being extracted as a date. All
  numeric patterns are now ASCII-only.
- Classification by fixed type-priority misread D5 as an occupancy
  certificate, because it *mentions* भोगवटा in its conditions. It now
  classifies by the earliest keyword in the document (headings are at
  the top) and reports the other types it saw mentioned.

## Form 3 analyser

Form 3 is always filed in English, so the Marathi limitation above does
not apply to it. A dedicated analyser (`rera_pipeline/form3/`) reads the
full regulation-prescribed structure rather than a handful of labels.
Verified page by page against both real Form 3 filings — which come from
two different CA firms and use noticeably different templates.

**Structure found in the real filings.** Tables A–D appear in both;
E–G only in one. The analyser records which sections a filing actually
contains rather than assuming a fixed shape:

| Section | Portia (5 pages) | Ganga Asmi (14 pages) |
|---|---|---|
| Table A — estimated cost | merged with Table B into one two-column table | separate table |
| Table B — actual cost incurred | (same table, "Incurred" column) | separate table |
| Progress / withdrawal summary | yes | yes |
| Table C — receivables from sold units | **aggregated per building** | **per individual flat** |
| Unsold inventory valuation (at ASR rate) | yes | yes |
| Table D — balance cost vs receivables | yes ("Additional information for ongoing projects") | yes |
| Table E — designated bank account | absent | yes |
| Table F — means of finance | absent | yes |
| Table G — CA comments + UDIN | signature only, no UDIN | yes |

**Why geometry, not text order.** Tesseract's flat text orders lines by
its own block logic, which on these two-column financial tables puts a
label several lines from its own amount, and on ruled tables drops whole
columns. The analyser works from word bounding boxes instead,
reconstructing rows from ruling lines where the table is bordered and by
y-clustering where it is not. Section boundaries are positional (page
*and* vertical position) because the Ganga Asmi filing starts Table B
half-way down the page where Table A ends, and the Portia filing puts
the sold and unsold tables on a single page.

**Arithmetic checks are the point, not a nicety.** Seven checks run the
document against itself — Portia passes 6 of 7, Ganga Asmi 5 of 7 (one
failure, one inconclusive, both explained below). The single most
valuable result of the whole exercise came from one of these failures:

> Portia's net withdrawable amount was read as `29,99,44,410`, but
> gross − withdrawn gives `29,92,44,410` — a 7,00,000 gap. Checking the
> rendered page directly, the document prints **29,92,44,410**: OCR had
> misread a single digit in the one number that determines how much
> money the promoter may withdraw. In isolation the misread figure looks
> entirely plausible; only the cross-check exposed it.

Because of that case, a failed check downgrades its operands to
`ambiguous` rather than reporting them as confident values, and failure
messages state that the cause may be either a misread digit *or* a real
inconsistency — the two are indistinguishable without looking at the
page.

**Per-flat extraction.** Ganga Asmi's Table C lists individual flats;
Portia's equivalent aggregates to one row per building. Two real bugs
were found and fixed here while testing:

1. *Fabricated flat numbers.* The first version regex-searched each
   row's concatenated text for a 3–4 digit number and called it the
   flat number — which matched digits **inside** rupee amounts.
   `6,159,047` produced "flat 159"; `5,826,127` produced "flat 826".
   Plausible-looking, entirely invented. Identity fields are now read
   only from whole words positioned left of the money columns.
2. *Column drift.* Values were read positionally (first amount =
   consideration, last = balance), so any row where OCR dropped a cell
   shifted every remaining value one slot — right headings, wrong
   numbers. Column x-ranges are now computed once across the whole
   table section and each value placed into its own column, so a
   missing cell stays empty instead of corrupting its neighbours.

Evidence the fix works: **70 of 77 per-unit rows now satisfy
`consideration = received + balance`**, a per-row self-check that does
not depend on any total and that column-shifted rows essentially never
pass. It runs as a formal check; the 7 that fail are reported with
their count rather than averaged away.

**Known limitations of the analyser.**
- Per-flat capture is partial: 101 rows read from Ganga Asmi's Table C
  (77 identified as per-unit, only 45 carrying a readable flat number —
  OCR drops the narrow left-hand identity columns on these dense,
  low-confidence pages). The amounts on the remaining rows are read and
  self-consistent but cannot be attributed to a specific flat, which
  the output states explicitly.
- Summing those rows does not match the figure the document carries
  into its own reconciliation. The analyser reports this as
  *inconclusive* — evidence that rows were missed, not that the
  document disagrees with itself — and prefers the document's printed
  total over a sum of rows wherever one is available.
- One cost line on Ganga Asmi picked up its neighbour's amount; the
  duplicate-amount guard catches this, marks both `ambiguous`, and says
  so. It does not resolve which is correct.
- Two values could not be read at all (Ganga Asmi's balance-cost-to-
  complete, Portia's handwritten signing date) because OCR produced
  nothing legible there. These are reported `not_found`, not guessed.
- Coverage of the 12 headline fields is 6/12 on each filing, largely
  because each document omits fields the other has (no UDIN on Portia,
  no promoter line on Ganga Asmi).
- Only two filings have been seen. A third CA firm's template is the
  most likely source of new surprises — twice in this exercise, looking
  at an unexamined page changed the conclusions.

## What this PoC demonstrates end to end

PDF + manifest ingestion (hash/size/page-count validation against the
manifest, warnings on mismatch) → native-vs-scanned page probing → real
Tesseract OCR with basic preprocessing → rule-based regex/keyword/label-value
extraction with page citation and evidence snippets → SQLite storage
(documents/runs/pages/fields/warnings) → a Flask UI to upload a PDF, watch
it process, and inspect OCR text, extracted fields and warnings per page.
All six real development PDFs (53 pages) were processed successfully
through this full path; no stage failed or required a holdout/fixture to
exercise.
