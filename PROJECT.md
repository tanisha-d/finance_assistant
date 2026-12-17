# Australian Personal Finance RAG Assistant

A retrieval-augmented question answering system over Australian personal
finance sources (ATO, ASIC MoneySmart, RBA, super fund PDSs), built with
LangChain, LangGraph, Hugging Face embeddings and Chroma.

**Status:** in development. Phase 1 (single-source ingestion) in progress.

---

## 1. What this is

A web app where an Australian user asks a personal finance question in plain
English and receives an answer grounded in current source documents, with
citations back to the specific paragraph and a statement of which financial
year the figures apply to.

The system answers **"how does this work"**, not **"what should I do."** That
distinction is a hard design constraint, not a stylistic preference — see
§7 (Regulatory posture).

### Example interaction

> **User:** If I salary sacrifice $10k on a $95k income, how much tax do I save?
>
> **System:** Retrieves the current ATO marginal rate table and the
> concessional contributions cap, computes the difference between the user's
> marginal rate and the 15% contributions tax in a deterministic Python tool,
> and returns the calculation with both source documents cited and the
> applicable financial year stated.

### Why this beats a general-purpose chatbot

Contribution caps, tax thresholds and the cash rate change regularly. A model
answering from parametric memory will confidently state stale figures. This
system retrieves from dated documents and surfaces the date, so the answer is
both current and auditable.

---

## 2. Target users

Scope is deliberately narrow. Two personas, chosen because their questions are
well served by plain-English regulator sources and sit clearly on the
information side of the advice line.

### Sam, 28 — "super is a black box"

A few years into full-time work, two or three lost super accounts, unsure
whether the fund is any good. Questions are **definitional** and resolve in a
single retrieval hop.

> What's the difference between balanced and growth? Are my fees high? Does my
> employer's contribution count toward the cap?

### Priya, 34 — deposit saving and first home

Comparing the First Home Super Saver scheme against holding cash, watching rate
announcements. Questions are **situational and multi-step**, often spanning two
sources and sometimes requiring arithmetic.

> How does FHSS actually work end to end? What did the RBA just decide and what
> does it mean for borrowing capacity?

### Why this pairing

The two personas share a corpus and a regulatory posture, but differ in query
complexity. That difference is what justifies an agentic graph rather than a
linear chain: Sam's questions take a single-hop path, Priya's need
decomposition and a calculation node. The split arises from the users rather
than being invented to make the architecture look sophisticated.

### Explicitly out of scope

SMSFs, franking credits, CGT strategy, age pension means testing, insurance
inside super, and anything aimed at retirees or sophisticated investors. These
are excluded to keep the corpus tractable and to avoid domains where a wrong
answer carries serious consequences.

---

## 3. Corpus

| Source | Content | Format | Update cadence |
|---|---|---|---|
| ATO | Contribution caps, FHSS, individual tax rates | HTML | Annual (1 July) |
| ASIC MoneySmart | Super basics, fees, buying a home | HTML | Irregular |
| RBA | Cash rate decisions, Statement on Monetary Policy | HTML / PDF | Monthly / quarterly |
| Super fund PDSs | Fees, investment options, minimums | PDF (tables) | Annual |
| APRA (optional) | Fund performance data | CSV / XLSX | Quarterly |

Roughly 200–400 documents. Large enough to be a genuine retrieval problem,
small enough to re-index in minutes during iteration.

### Freshness as a first-class concern

Because caps reset on 1 July and the RBA Board decides eight times a year, every
chunk carries `effective_fy` and `retrieved_on` metadata, retrieval prefers
current-period documents, and generated answers must state the applicable
period. This is treated as a core feature rather than a later refinement — it
is the failure mode that most naive RAG implementations exhibit, and it is
genuinely hard to get right.

### Live-updating source: the RBA cash rate

Most of the corpus is fetched once and re-indexed each financial year. The RBA
cash rate is the exception: it changes (or is confirmed unchanged) after each
Monetary Policy Board decision, and a stale value is a wrong answer to Q017.
`ingest/rba_watch.py` handles it:

- **Gated by the Board calendar, not polled.** `config/rba_meetings.yaml` lists
  decision days (the second day of each two-day meeting, announced 2.30pm
  Sydney time). A scheduled GitHub Actions job wakes on Tuesdays and
  Wednesdays — every decision day is a Tuesday — and the script exits without
  touching the network unless today is a decision day or the day after.
- **The page corrects the calendar.** The "next update" date printed on the
  RBA page is added to the gate, so a rescheduled meeting is still caught; a
  mismatch with the YAML logs a warning.
- **Change detection on parsed fields**, not raw HTML (which changes with
  cookie banners and session noise). The fingerprint includes the next-update
  date so a *hold* — same rate, same effective date — still registers as a new
  decision.
- **Fails loudly.** An unparseable or implausible page writes nothing and exits
  non-zero. A page that still shows the old "next update" the day after a
  decision exits with code 3, which fails the job and triggers GitHub's
  notification, so a missed update cannot pass silently.
- **History accumulates.** Each decision is appended to
  `data/rba/cash_rate_history.csv` (including holds, with change in basis
  points), building the 12-month series Q019 needs.
- **Supersede, don't delete.** Indexing (`--index`, run locally or at deploy,
  deliberately not in the scheduled job) adds a new chunk and flags earlier
  ones from the same URL `is_current=False`. Retrieval filters to current for
  "what is the rate" questions while history stays available for "how has it
  moved". This is the defence against successive near-identical snapshots
  crowding the top-k.

Scope limit: the overview page carries only the rate, its effective date and
the next decision date. The *reasons* for a decision (Q018) and the inflation
outlook (Q020) are in the decision statement and the quarterly Statement on
Monetary Policy, which are not yet automated. The history CSV also starts from
the first observed decision, so the 12 months before that need a one-off
backfill from an RBA table.

---

## 4. Architecture

### Pipeline

```
Source documents
      |
      v
  Ingestion  ──  fetch, section-aware split, chunk, attach metadata
      |
      v
  Embedding  ──  BAAI/bge-base-en-v1.5 (Hugging Face, local)
      |
      v
   Chroma    ──  persistent local vector store with metadata filtering
      |
      v
  LangGraph agent
      |
      +-- classify query (simple | multihop | calculation | refuse)
      +-- retrieve (hybrid: BM25 + dense, top 20-50 candidates)
      +-- rerank (cross-encoder, keep top 3-5)   [optional, Phase 5.5]
      +-- decompose into sub-queries      [multihop path]
      +-- calculate via Python tools      [calculation path]
      +-- synthesise with citations
      +-- self-critique, re-retrieve if weak
      |
      v
  Streamlit UI
```

### Why LangGraph rather than a linear chain

A linear retrieve-then-generate chain handles Sam's definitional questions
fine. It fails on Priya's, which need decomposition ("how does FHSS work end to
end" is four sub-questions), and on any question requiring arithmetic. The
graph adds conditional routing, a tool-calling node, and a retry edge when the
first retrieval is weak.

The linear version is retained rather than deleted, so the two can be compared
on the same eval set (§6).

### Calculations are deterministic, not generated

Numbers are retrieved from documents; the arithmetic is performed in Python.
Language models are unreliable at multi-step arithmetic, and no amount of
prompt engineering or evaluation fixes that. The calculation node receives
extracted values as structured input and returns a computed result, so
retrieval errors and computation errors remain separately diagnosable.

### Calculation design: grounded vs. formula-only inputs

Not every calculation question is answerable the same way. Two kinds exist in
the eval set, and the calculation node's design depends on telling them apart.

**Grounded** — the number comes from a retrieved document, then arithmetic is
applied (Q030 marginal tax rate, Q031 salary-sacrifice saving, Q032 remaining
cap room, Q035 fee comparison). The risk here is silent incorrectness: the ATO
resident tax rate table explicitly **excludes the 2% Medicare levy**, so a
calculation node that multiplies the retrieved marginal rate directly will
understate tax by a consistent, predictable amount unless the levy is added as
an explicit adjustment step. This is a correctness bug waiting to happen, not a
design question, but it only surfaces once someone checks the maths by hand —
exactly the kind of error an eval harness should catch deliberately rather than
by accident.

**Formula-only** — no document in the corpus contains the needed figure at
all, because the number isn't published as static text (Q033 repayment impact
of a rate change, Q034 LMI premium on a purchase). Q033 is answerable as a pure
amortisation formula with no retrieval step. Q034 is harder: LMI premiums are
set per-insurer (Genworth, Helia/QBE) and typically published through
interactive calculators rather than a static rate table, so it may have no
clean ingestable source at all — in which case the system explains the method
rather than returning a number, and that limitation is stated plainly rather
than papered over with a guess.

#### Two designs considered

**Option A — one calculation node, internally branched.** A single node reads
a `grounding` field (`retrieved` | `formula` | `unavailable`) set by the
classifier and branches internally: pull-and-adjust for grounded questions,
run a Python formula for formula-only ones, return a stated limitation for
unavailable ones.

- *Pros:* smaller graph, one tool-calling node to build and trace, reuses the
  existing eval CSV schema with a single added column, fastest to ship.
- *Cons:* the node carries three different kinds of logic internally, which
  can make its traces harder to read in LangSmith (a trace just says
  "calculation node ran," not which path), and the distinction between
  grounded and ungrounded answers is enforced by convention inside the node
  rather than by the graph's shape.

**Option B — two separate nodes, split at the router.** The classifier routes
three ways: `grounded_calculation` (retrieve, then compute), `formula_calculation`
(compute directly, no retrieval), and `unanswerable` (fixed limitation
response). Each path is its own node with its own tool set.

- *Pros:* the graph's shape itself documents the grounded/ungrounded
  distinction, which reads well in a portfolio write-up ("separated these
  because conflating them would blur what's cited and what isn't") and gives
  cleaner, separately-traceable nodes in LangSmith.
- *Cons:* larger graph, a three-way router instead of a binary one, more nodes
  to build and test for a project at this scale — added architectural surface
  area that doesn't change what the system can actually answer.

#### Decision

**Option A**, for now. The distinction still shows up in eval results and
traces via the `grounding` tag even without a separate node, and Option B's
benefit is mainly rhetorical at this corpus size. Revisit as Option B only if
the calculation node's internal branching becomes genuinely hard to maintain,
or if a future expansion (more calculation types) makes a dedicated router
step worth its added complexity.

`eval_questions.csv` gets a `grounding` column so this distinction is encoded
as data the harness reads, rather than logic duplicated in the node itself.

### Reranking as an optional second stage

Embedding search is fast because chunks are vectorised in advance, independently
of any query. That independence is also its weakness: the model never sees the
question and the chunk together, so it matches on general semantic similarity
rather than on whether the chunk answers the question.

A cross-encoder reranker scores the query and a candidate chunk as a pair, which
is substantially more accurate but far too slow to run across a whole corpus.
The standard pattern is therefore two-stage: retrieve 20–50 candidates cheaply
with embeddings, rerank them, and pass only the top 3–5 to the prompt.

This corpus is a good fit for reranking because it contains many near-duplicates
— successive RBA statements, several PDSs describing similar balanced options —
which is precisely where dense retrieval alone struggles.

It is deliberately **deferred to Phase 5.5** rather than built in from the start.
Reranking selects better from a candidate set; it cannot rescue a candidate set
produced by poor chunking. Fixing chunking and hybrid retrieval first means the
reranking result is a clean measurement rather than a confound. Reported as a
tradeoff: precision gain against added per-query latency.

Planned implementation: `BAAI/bge-reranker-base`, which pairs with the `bge`
embeddings already in use and runs locally on CPU at no cost. Cohere Rerank is
the hosted alternative — better quality, but adds an API key and per-query cost.

---

## 5. Vector database: why Chroma

### What a vector store does here

The embedding model maps each chunk to a ~768-dimensional vector encoding its
meaning; semantically similar chunks land near one another. At query time the
question is embedded the same way and the nearest chunks are retrieved.

Brute-force comparison against every stored vector is fine at this scale but
does not generalise, so vector databases provide an approximate
nearest-neighbour index (typically HNSW) giving sub-linear search. Equally
important for this project, they store and filter on metadata, persist to disk,
and support incremental updates without a full rebuild.

### Decision

**Chroma**, for Phase 1 and likely well beyond.

Rationale:

- **Runs in-process.** `pip install chromadb` and indexing works. No server, no
  Docker, no API key. At the start of a project, iteration speed dominates.
- **First-class metadata filtering.** The freshness design depends on filtering
  by `effective_fy` and `doc_type` at query time.
- **Local persistence.** The index survives restarts without a managed service.
- **Direct LangChain integration**, so swapping it out later is a small change
  behind a common retriever interface.

### Alternatives considered

**FAISS** — Meta's similarity search library, and the fastest option at this
scale. Rejected because it is an index rather than a database: no metadata
store, no filtering, no persistence beyond serialising to a file. Supporting
`effective_fy` filtering would mean building a parallel metadata store and
reconciling it with the index by hand. Worth knowing regardless, since it
underpins several higher-level systems.

**Pinecone** — fully managed, no operational burden, scales far past anything
needed here. Rejected on cost and iteration friction: it requires an API key
and adds network latency to every retrieval during a phase involving many
repeated eval runs. A reasonable choice for a deployed commercial product.

**Weaviate** — full-featured open-source server with built-in hybrid search and
a rich filtering model. Rejected because it requires running a container, which
is unnecessary infrastructure for a 400-document corpus. Its native hybrid
search is a genuine advantage that will have to be built manually here.

**Qdrant** — open-source, strong filtering, good performance, sensible upgrade
path if Chroma becomes limiting. Rejected for Phase 1 on the same
container-friction grounds. The most likely destination if this project grows.

**pgvector** — a Postgres extension. Compelling when data already lives in
Postgres: one database, real SQL joins, transactional guarantees, and no extra
system to operate. Rejected because there is no existing Postgres dependency
here and adopting one solely for vector search adds setup without benefit. It
is the pragmatic production default in many organisations.

### Honest caveat

At 400 documents, the choice of vector store is not a meaningful engineering
decision. Chunking strategy, embedding model choice, and the addition of hybrid
retrieval will each move retrieval metrics far more than swapping stores would.
Chroma was chosen to minimise friction, and the retriever interface is kept thin
so the decision stays cheap to revisit.

---

## 6. Evaluation

The eval harness is built **before** any tuning, so that every subsequent
change produces a measurable delta rather than an impression.

### Golden dataset

`eval_questions.csv` — hand-written questions, each with expected source
document, a reference answer, the applicable financial year, and tags
(`simple`, `multihop`, `calculation`, `freshness`, `advice`, `out-of-scope`).

Reference answers are written **source-first**: read the document, then write
the questions it answers and summarise the answer from that text. Answers are
never written from memory, and never generated by the system under test —
the first bakes in the author's misconceptions, the second measures
self-consistency rather than correctness.

The set includes questions the system should **refuse** (personal advice,
speculation) or **flag** (out of scope). Measuring graceful failure matters as
much as measuring success.

### Metrics

**Retrieval** — recall@k and MRR, reported per tag. Most RAG failures originate
here, and if retrieval is broken no prompt engineering recovers it.

**Generation** — faithfulness (is every claim supported by retrieved context),
answer relevance, and correctness against the reference. Scored with RAGAS
and/or an LLM judge.

**Calculation** — exact match or tolerance-based comparison against a reference
value, scored separately from retrieval so that a correct method applied to
stale inputs is distinguishable from a wrong method.

**Freshness** — does the answer state the correct financial year, and does it
use current-period figures. Reported as its own category.

### Offline experiments, not A/B tests

A/B testing splits live traffic between variants and measures user behaviour.
With no users, that is not available. What is done here is **offline
evaluation**: running configurations against a fixed question set and comparing
scores — an ablation study.

Planned comparisons:

| Experiment | Hypothesis |
|---|---|
| Chunk size 512 vs 1024, overlap on/off | Larger chunks help multihop, hurt precision |
| Dense vs hybrid (BM25 + dense) | Hybrid wins where exact scheme names matter |
| `bge-base` vs `bge-large` | Marginal gain, meaningful latency cost |
| With vs without reranker | Improves precision@k where near-duplicates crowd top-k, at a latency cost |
| Linear chain vs LangGraph | Large gain on multihop, none on simple |

### Known limitation

LLM-as-judge scoring is noisy. Roughly 20% of judgements are spot-checked
manually and the agreement rate is recorded.

---

## 7. Regulatory posture

Providing personal financial advice in Australia requires an AFS licence. This
system is scoped to **general information only**: it explains how schemes,
caps and products work, and declines to recommend a course of action.

Consequences for the design:

- Refusal behaviour is an evaluated feature, not a prompt afterthought
  (see the `advice` tag in the eval set).
- Answers present options and tradeoffs rather than recommendations.
- Every answer carries a general-information disclaimer and cites its sources.
- Comparative questions ("how does FHSS compare to a savings account") are
  answered by laying out both mechanisms, not by naming a winner.

---

## 8. Build phases

| Phase | Work | Exit criteria |
|---|---|---|
| 1 | Ingest one ATO page, chunk, embed, index in Chroma | Q001–Q005 retrieve plausible chunks |
| 2 | Eval harness reporting recall@k per tag | Baseline scores recorded |
| 3 | Expand corpus: MoneySmart, RBA, PDSs | Eval re-run after each source added |
| 4 | Linear LangChain RAG chain with citations | Generation metrics baseline |
| 5 | LangGraph agent: router, decomposition, calculation node | Measured improvement on multihop and calculation tags |
| 5.5 | Cross-encoder reranking over hybrid candidates | Precision@5 delta and latency cost both recorded |
| 6 | Streamlit UI, deployment, write-up | Clickable demo |

Corpus expansion is evaluated incrementally to catch the common regression
where adding near-duplicate documents (successive RBA statements, for example)
crowds the top-k results and degrades retrieval.

---

## 9. Stack

| Layer | Choice | Note |
|---|---|---|
| Orchestration | LangChain, LangGraph | Chain first, graph second, both retained |
| Embeddings | `BAAI/bge-base-en-v1.5` | Hugging Face, runs locally, no API cost |
| Vector store | Chroma | See §5 |
| Generation LLM | `openai/gpt-oss-120b` via Groq (free tier) | Chosen 2026-12-01, see §15; response caching still to build |
| Keyword retrieval | BM25 (`rank_bm25`) | For hybrid retrieval in Phase 5 |
| Reranker | `BAAI/bge-reranker-base` | Optional second stage, Phase 5.5 |
| Evaluation | RAGAS, custom harness | Per-tag reporting |
| UI | Streamlit | Fastest path to a demo |

---

## 10. Open questions

- Do LMI premium tables exist in a usable public form, or does that question
  become a method explanation rather than a calculation? **Investigated
  2026-10-15:** Helia (the underlying insurer) publishes no static rate card,
  only an interactive fee estimator. Canstar publishes a static, dated,
  attributed table ("figures courtesy of Helia's LMI fee estimator, correct
  as of 14 August 2026"), but it's keyed by fixed property-value/deposit
  bands for a non-first-home-buyer, 30-year loan, and doesn't contain Q034's
  exact scenario — usable only as an interpolated estimate with caveats
  stated, not an exact figure. Currently `unavailable` in the eval set; see
  the live-estimator option below for a path to a real answer.
- Loan repayment maths is implemented, not retrieved. Is that consistent with
  the "grounded in sources" framing, or does it need separate labelling in
  the UI?
- Local generation model (Ollama) versus API: cost and reproducibility against
  answer quality.
- How to handle a mid-year threshold change that invalidates cached reference
  answers in the eval set.

### Future enhancement: live tool call for LMI (not RAG)

Helia publishes an interactive fee estimator
(helia.com.au/the-hub/calculators-estimators/lmi-fee-estimator) whose form
fields — property value, deposit, first-home-buyer flag, loan term, occupancy
type — match Q034 exactly. Getting a real number out of it is architecturally
different from everything else in this project, which is worth naming
explicitly rather than quietly bolting on:

- **It isn't retrieval.** There is no document to chunk, embed, or cite a
  paragraph from. The citation becomes "queried Helia's live estimator on
  {date}," not a source document and section. This is a live tool call -
  closer to a weather API than a vector search - and the LangGraph calculation
  node would need a genuine browser-automation or API tool, not a retriever.
- **It can't be pre-indexed.** Every Q034-style question needs a live
  round-trip at query time, unlike every other source in this corpus, which
  is fetched once and indexed. That's a new failure mode (page layout changes,
  form fields reorder, selectors break) and added latency on exactly the kind
  of question that's otherwise cheap to answer.
- **Terms of use are unconfirmed.** The page's Terms of Use weren't readable
  from a plain fetch; automating form submissions against someone else's
  calculator for a public portfolio project deserves a manual check of those
  terms before building it, not an assumption that it's fine.

Deliberately deferred. It's a genuinely interesting Phase-2-or-later feature -
"the system can also call live external tools, not just retrieve from its
corpus" is a good line for a README - but building browser automation into
the very first calculation node, before the core retrieval pipeline even
works, is the kind of scope-creep that stalls projects. Revisit once Phases
1-5 are working end to end.

---

## 11. Repository layout (planned)

```
.
├── README.md
├── PROJECT.md                  # this document
├── data/
│   ├── raw/                    # fetched source documents
│   └── eval_questions.csv      # golden dataset
├── ingest/
│   ├── ingest_ato.py           # Phase 1: single source
│   ├── ingest_moneysmart.py
│   ├── ingest_rba.py
│   └── ingest_pds.py
├── rag/
│   ├── chain.py                # linear baseline
│   ├── graph.py                # LangGraph agent
│   ├── retrievers.py           # dense, BM25, hybrid
│   └── tools.py                # deterministic calculations
├── eval/
│   ├── harness.py
│   └── results/                # scored runs, one per experiment
└── app/
    └── streamlit_app.py
```


## 12. Ingestion pipeline (built)

fetch (robots-aware, disk-cached) -> `extract` (per-site profile: ATO `section#content`, MoneySmart `main#mainContent`; widgets, tooltips and chrome stripped) -> `chunking` (heading-aware, worked examples never mixed with rules, "lead:" sentences kept with their list, tables whole or split by row with caption repeated, small sections merged forward) -> `embeddings` (BGE, query prefix on queries only) -> `store` (Chroma, cosine, replace-by-URL).

Freshness metadata per chunk: `effective_fy` (manifest, else inferred from page text, never a future FY), `fy_source`, `fy_mentions`, `page_updated`, `is_example`. `section_policy: current_fy_only` drops historical tables from the ATO tax-rates page. Chunk size, overlap and min-section length are eval variables in `rag/config.py`.

### PDF ingestion (product disclosure statements)

`ingest/pdf.py` turns a PDF into the same `Page`/`Block` structure as a web page, so it goes through the same chunker. Headings are recovered from font size (and short fully-bold lines), tables from pdfplumber's ruled-line detection (rows render as `Column: value | Column: value`), and a heading starting "Example" opens an example section (PDS fee examples use made-up balances). Repeated margin text and page numbers are dropped. Every block and chunk carries its 1-based `page` for citation, and the fund name is prefixed onto the title so it appears in every chunk header (needed to tell funds apart in Q022). `effective_date` comes from the issue date on the first pages. PDFs are fetched through the same robots-aware, cached `Fetcher` (`get_bytes`, cached as `.pdf`). Manifest: `config/discovered_pds.yaml` (AustralianSuper = Fund A, Hostplus = Fund B).

Known limits, to check against the first real PDS: two-column layouts are read across the full width; borderless tables are read as plain text; scanned PDFs raise an error (no OCR). Tests use a PDF built in-process (`tests/test_pdf.py`).

### Chunking: methods considered and what we chose

Chunk size is measured in **characters** (not tokens). 800 chars is roughly 150-200 tokens; BGE truncates at 512 tokens (~2,000 chars of prose, but only ~1,100 for dense number tables; see E5), so text chunks sit well under the limit. If anything the risk is chunks being too *small* (a rule split from its condition), not too big.

| Method | How it splits | Strength | Weakness |
|---|---|---|---|
| Fixed-size | Every N chars/tokens, optional overlap | Simplest | Cuts mid-sentence and mid-table |
| Recursive character | Paragraph, then line, then sentence, then word (LangChain `RecursiveCharacterTextSplitter`) | Respects natural breaks, no structure needed | Blind to headings, tables, examples |
| Sentence / paragraph | One unit per sentence or paragraph | Clean boundaries | Wildly uneven sizes |
| **Structure-aware** | On the document's own headings, sections, tables | One topic per chunk; heading gives context | Needs a parser per source |
| Semantic | Cuts where sentence embeddings shift in meaning | Topic-coherent | Extra embedding pass; little gain on already well-structured pages |
| Hierarchical / parent-child | Match small chunks, return the larger parent | Precision plus context | Two levels to store |
| Sliding window | Heavily overlapping windows | Little edge loss | Duplication |
| Agentic / LLM-based | An LLM picks boundaries or summarises | Best boundaries | Costly, non-deterministic |
| Late chunking | Embed the whole document, then pool per chunk | Chunks keep document context | Needs a long-context embedding model |

**Chosen: structure-aware as the backbone, recursive-style splitting as the fallback.** ATO and MoneySmart pages are already organised into H2/H3 sections of one idea each, so splitting on headings reuses that for free; semantic chunking would pay for an embedding pass to rediscover boundaries the headings already give us. Rules (`ingest/chunking.py`):

1. Never cross an H2 boundary.
2. Worked examples are never mixed with normative text (`is_example`), because ATO examples use made-up figures that must not be cited as the rule.
3. A sentence ending in ":" stays with its list.
4. Sections under 250 chars merge forward (no stub chunks).
5. Paragraphs pack greedily to ~800 chars; only a single over-long paragraph is split mid-text, on sentence boundaries, with 150 chars of overlap.
6. Tables stay whole up to 1,000 chars (2,000 until E5); larger ones split by row with the caption repeated. Rows render as `Column: value | Column: value` so a row stands alone.
7. Every chunk carries `Page title > Section path` as a header line, plus `effective_fy` and `fy_mentions`.

**Experiments to run (offline ablations, recall@k by question tag):**
- Baseline: plain `RecursiveCharacterTextSplitter` at the same size, as the control.
- Size sweep: 400 / 800 / 1,600 chars (`CHUNK_SIZE`, `MIN_SECTION_CHARS`, `TABLE_MAX_CHARS` in `rag/config.py`).
- Parent-child retrieval: first upgrade to try if multi-hop questions (rule plus condition) fail at 800.
- Semantic chunking: comparison only; expected to add little here.

## 13. Issues found and fixed

### `effective_fy` tagged current guidance with a historical year (found 2026-10-16)

**Found by:** reviewing `data/processed/chunks.jsonl` after the first full ingest (39 pages, 433 chunks). 84 chunks carried `effective_fy` of 2017-18, 2019-20 or 2022-23 on pages that are live ATO guidance.

**Cause:** the page-level `effective_fy` was the latest FY named anywhere in the page's non-example text, stamped on every chunk. `rag/fy.py` also reads any "1 July YYYY" as the start of that FY. Pages whose only dates were a scheme start date or a rule-change boundary therefore took that old year:

| Page | Was | Source of the year |
|---|---|---|
| FHSS: about your contributions | 2017-18 | "on or after / before 1 July 2017" (scheme start; 2 of 12 chunks) |
| FHSS: about release amounts | 2017-18 | "starting on or after 1 July 2017" |
| Restrictions on voluntary contributions | 2022-23 | heading "2022-23 financial year and later" (rule boundary) |
| Options for adding to your super | 2019-20 | "(withdrawn from 1 July 2019)" in one chunk |

**Why it mattered:** freshness is a core feature (section 3). Retrieval prefers current-period chunks and answers state the applicable year, so live guidance tagged 2017-18 would be ranked down or reported with the wrong year.

**Fix** (`ingest/chunking.py`, `build_chunks`): `effective_fy` now means *the period the page is current for*.
- Manifest value wins (unchanged).
- If the page names the current FY, use it (`fy_source: page_text`, unchanged).
- If it names only past years, tag it with the fetch-date FY (`fy_source: retrieved`). The old years remain on the chunk in `fy_mentions` and are never used for freshness.
- If it names no FY at all, `n/a` (`fy_source: none`, unchanged).

**Result:** the four pages above, 54 chunks, now read 2026-27 with `fy_source: retrieved`. Overall: 192 chunks 2026-27, 241 `n/a`, none historical. Regression test: `test_past_only_mentions_are_history_not_currency`.

**Follow-up (2026-10-19): no `n/a` at all.** Every chunk now has `effective_fy`, so a manifest `n/a` and a page naming no year are both treated as undated and tagged `retrieved`. New `effective_date` records the date of the data: the page's own "Last updated" if it has one, else the fetch date. Result: 414 chunks, all 2026-27 (295 `retrieved`, 105 `page_text`, 14 `manifest`), none empty. A page with no source year is tagged by fetch date, so `effective_fy` says "current when fetched", not "the source states this year"; `fy_source` records which.

**Same-day bug found in the same check:** the `current_fy_only` filter on the ATO tax-rates page never dropped the 1984-1999 tables, because `rag/fy.py` only recognised years starting `20`, so "1990-91" went undetected and the old tables inherited the page's 2026-27 tag (Q030's top hits were "tax rates 1990 to 1999"). The regex now accepts 19xx; 19 chunks of pre-2010 tables are dropped. Test: `test_find_fy_mentions_pre_2000`.

**Known limits:**
- `retrieved` means "current as at fetch". It goes stale after the next 1 July unless the page is re-fetched; the existing `stale? effective_fy < current` warning in `ingest/run.py` covers that.
- Four stray footnote chunks under the "tax rates 2010 to 2019" heading (levy notes with no year in the text) still pass the `current_fy_only` filter. Fix if they surface in retrieval: drop sections whose heading names a past range.
- Not done: a separate field for rule-anchor dates (`from:2017-07-01`). `fy_mentions` already preserves the years; add it only if a feature needs to filter on them.

### Smaller fixes made alongside
- `chunks.jsonl` was written without an encoding, so on Windows it was cp1252 and failed to load as UTF-8 (`ingest/run.py`). Now UTF-8.
- Two YAML manifest notes were invalid (`config/discovered_fhss.yaml`, `config/discovered_moneysmart.yaml`): a quoted string followed by text, and `: ` inside a plain value. Both are now `>-` block scalars.
- The default `User-Agent` with a `contact: <email>` suffix was rejected by ato.gov.au with HTTP 403. Shortened to `au-finance-rag/0.1` (`ingest/http.py`).
- `tests/test_ingest.py` read fixtures without an encoding and failed on Windows. Now UTF-8.

## 14. Experiment log

All runs: BGE-base, dense only, 615 chunks, 800-char chunks, 25 scoreable questions, answer key `data/eval_answer_key_DRAFT.csv` (draft, not yet reviewed; page-level). Raw runs in `eval/results/`.

### E0/E1 (2026-11-30): excluding worked examples from retrieval

| Run | MRR | recall@1 | recall@3 | recall@5 | all@5 | all@30 | sec@5 |
|---|---|---|---|---|---|---|---|
| `baseline_800` (examples included) | 0.892 | 0.84 | 0.96 | 0.96 | 0.167 | 0.833 | 0.80 |
| `baseline_800_noex` (excluded) | 0.870 | 0.80 | 0.96 | 1.00 | 0.167 | 1.000 | 0.85 |

**Decision:** exclude `is_example` chunks by default (`eval/smoke.search`; `--include-examples` to compare). It is a project rule, and `baseline_800_noex` is the baseline for later experiments. Q011 improved (rank 7 to 4); Q009 dropped (rank 1 to 3). With 25 questions one question moves recall by 0.04, so treat small deltas as noise.

**Open:** PDS fee examples are excluded too, though some fee figures appear there. `all@k` is capped by the key where more than k pages are required (Q007 needs six).

### E2 (2026-11-30): RBA pages added to the corpus

`fullcorpus_800_draftkey`: 751 chunks (136 RBA), examples excluded, Q017-Q020 now scoreable (29 questions). MRR 0.888, recall@1 0.828, recall@3 0.966, recall@5 1.0. Not comparable one-to-one with E1 (different corpus and question set), and the key is still unreviewed; the RBA rows accept any page of the right type, so they are lenient.

Open: `rba_watch` snapshot not yet indexed; RBA `effective_date` is the fetch date, not the publication date; a few contact/download noise chunks; heading titles lack a separator ("November 20263. Outlook"); Q017 retrieves cash-rate history table chunks, which may hold superseded rates.

**Fixed (2026-11-30):** `rba_watch` failed on the live wording "Effective date <date>". Once indexed, the snapshot ranked 28th for Q017 behind 2017-2021 history rows; leading its text with "Current cash rate" moved it to rank 1 (distance 0.373 to 0.226). History rows still fill ranks 2-5, so generation must take the current rate only from the snapshot chunk. Harness scores did not change because the Q017 key accepts any RBA rate page.

### E3 (2026-12-01): final pre-sweep baseline, `baseline_final_800`

746 chunks from the full re-index plus the cash-rate snapshot; examples excluded; 29 questions; answer key reviewed by Tanisha. MRR 0.888, recall@1 0.828, recall@3 0.966, recall@5 1.0, all@5 0.167, all@30 1.0, sec@5 0.95 (after fixing three unmatchable section hints: Q004, Q016, Q017). **Compare chunk-sweep runs with this one.**

RBA extraction fixed first: publication date from `dc.date` (now `effective_date`; the history page has none and keeps the fetch date), contact/download/related-link blocks dropped, title parts separated.

### E4 (2026-12-01): chunk-size sweep

Same pages, BGE-base, dense only, examples excluded, 29 questions. `CHUNK_SIZE`, `MIN_SECTION_CHARS`, `TABLE_MAX_CHARS` scaled together; overlap fixed at 150. Built in temporary indexes; the 800 control reproduced `baseline_final_800`.

| Size / min / table | Chunks | MRR | recall@1 | recall@3 | recall@5 | all@5 | all@10 | sec@1 | sec@5 | Chunks over 512 tokens |
|---|---|---|---|---|---|---|---|---|---|---|
| 400 / 125 / 1000 | 1360 | 0.876 | 0.793 | 0.966 | 1.000 | 0.000 | 0.000 | 0.50 | 0.90 | 0 |
| 800 / 250 / 2000 | 747 | 0.888 | 0.828 | 0.966 | 1.000 | 0.167 | 0.333 | 0.65 | 0.95 | 10 |
| 1600 / 500 / 4000 | 471 | 0.893 | 0.862 | 0.897 | 0.931 | 0.167 | 0.333 | 0.60 | 0.90 | 15 |

**Decision: keep 800.** 400 is worse on recall@1, section hits and multihop coverage (more chunks per page compete for the same k). 1600 gains one question at rank 1 but loses recall@3/@5, and Q011 drops out of the top 30. MRR differences are within one-question noise, so this rejects the other two sizes more than it proves 800 optimal.

**Follow-ups:** some table chunks at 800 exceed the embedder's 512-token limit and are truncated (try a lower `TABLE_MAX_CHARS` alone); `all@k` is low at every size, so multihop needs decomposition or hybrid search, not chunk size; plain `RecursiveCharacterTextSplitter` control still to run.

### E5 (2026-12-01): table size limit alone

`TABLE_MAX_CHARS` only; 800 / 150 / 250 unchanged. Temporary indexes, dense, 29 questions.

| `TABLE_MAX_CHARS` | Chunks | Chunks over 512 tokens | MRR | recall@1 | sec@1 |
|---|---|---|---|---|---|
| 2000 | 747 | 10 | 0.888 | 0.828 | 0.65 |
| 1500 | 759 | 2 | 0.888 | 0.828 | 0.65 |
| 1000 | 785 | 0 | 0.888 | 0.828 | 0.65 |

Every question had the same first-hit, all-pages and section rank in all three runs. **Decision: 1000.** No measured retrieval cost, and no text is cut off by the embedder. The key does not test figures deep inside long tables, so it cannot show a gain either. Real index rebuilt (`dense_800_t1000` reproduces the scores); this is the baseline for E6 and E7.

### E6 (2026-12-01): keyword and hybrid retrieval

`rag/retrievers.py`: BM25 (`rank_bm25`, small stopword list), and hybrid = Reciprocal Rank Fusion of dense and BM25 (constant 60, 50 candidates each, equal weight). Standard values, not tuned. `python -m eval.harness --retriever dense|bm25|hybrid`.

| Retriever | MRR | recall@1 | recall@5 | all@5 | all@10 | sec@5 |
|---|---|---|---|---|---|---|
| dense | 0.888 | 0.828 | 1.000 | 0.167 | 0.333 | 0.95 |
| BM25 | 0.635 | 0.517 | 0.862 | 0.333 | 0.333 | 0.60 |
| hybrid | 0.801 | 0.724 | 0.897 | 0.167 | 0.500 | 0.75 |

**Decision: keep dense as the default.** Contrary to the expectation in s6, hybrid is worse: Q010, Q011 and Q035 leave the top 5, and Q001 and Q030 fall from rank 1. Gains: Q009 (3 to 1) and one more multihop question complete at k=10. Not yet tried: weighting dense higher, a reranker over the hybrid candidates (Phase 5.5), query decomposition. Tuning weights on these 29 questions would overfit without a held-out set.

### E7 (2026-12-01): plain splitter control

`eval/baseline_split.py`: LangChain `RecursiveCharacterTextSplitter`, 800 / 150, over the same extracted pages. Headings stay inline and worked examples are removed first, so the control benefits from the custom extractor; only chunking differs. Tables are split as ordinary text. Its `section` label is assigned by chunk midpoint (not embedded), so its sec@k is approximate. Dense, 29 questions.

| Chunker | Chunks | MRR | recall@1 | recall@5 | all@5 | all@10 | sec@1 | sec@5 |
|---|---|---|---|---|---|---|---|---|
| structure-aware (header: title > section) | 785 | 0.888 | 0.828 | 1.000 | 0.167 | 0.333 | 0.65 | 0.95 |
| recursive, no header | 709 | 0.898 | 0.828 | 1.000 | 0.000 | 0.333 | 0.55 | 0.95 |
| recursive + page title | 709 | 0.930 | 0.897 | 0.966 | 0.000 | 0.500 | 0.60 | 0.85 |

**Result: structure-aware chunking does not win on page-level retrieval.** Recursive + title puts two more questions at rank 1; structure-aware is better on section hits, on all@5 (one question) and keeps Q011 in the top 5 (rank 4 against 7). All differences are one or two questions.

**Decision: keep structure-aware for now**, for section-level citations, row-wise table splitting with captions, and enforced separation of examples; none of these is fully measured by a page-level key. This is not a retrieval-score win and should not be presented as one.

**Next:** (a) structure-aware chunks with a title-only header, to test whether the long section path is what costs rank-1 hits; (b) a stricter answer key (section or passage level, more questions) so chunkers can be told apart.

## 15. Linear RAG chain (Phase 4)

`rag/chain.py` (retrieve, prompt, model, checks), `rag/llm.py` (model provider), `rag/ask.py` (CLI). Started 2026-12-01. Tests use a fake model. First real run (2026-12-01, Q001): answered with the $32,500 cap, FY 2026-27 and a correct citation to the ATO cap page; the other eval questions have not been run yet.

**Model:** `openai/gpt-oss-120b` (open weights) hosted by Groq, through its OpenAI-compatible API; override with `ANSWER_MODEL` or `--model`. Questions and retrieved text leave the machine.

How it was chosen (2026-12-01): Hugging Face Inference Providers was picked first, then dropped before any call because its pricing page showed no monthly credit for free accounts. Groq has a free tier serving the same model. Alternative not taken: a small local model in Ollama (free and private, but weaker, likely slow without a GPU, and awkward to deploy). Groq's free-tier limits did not load from its docs; the paid Developer base limits are 30 requests and 8,000 tokens a minute, 200,000 tokens a day, so evaluation runs need pacing and cached responses.

**Retrieval:** dense, top 5, examples excluded (E6: not hybrid).

**Rules enforced in code, not left to the prompt:**
- Nothing within the distance threshold: reply "not found" without calling the model.
- No valid citation, or a citation to a source that does not exist: answer withheld.
- A $ or % figure whose value is in neither a cited source nor the question: answer withheld (memory or model arithmetic).
- Source list, FY or fetch date, and disclaimer are written from chunk metadata.

**Prompt-only (needs evaluation):** no recommendations, declining advice and speculation, no arithmetic, current cash rate only from the snapshot chunk.

**Distance threshold (`MAX_DISTANCE = 0.45`):** top-hit cosine distance over the eval questions plus a few unrelated ones. Answerable questions 0.150 to 0.415; franking credits (out of scope) 0.434; passport 0.443, negative gearing 0.455, AFL 0.540, banana bread 0.628; age pension 0.319 and Victorian stamp duty 0.381 (neither covered). The ranges overlap, so the threshold only removes clearly unrelated questions; otherwise the model must say it cannot answer. Based on a handful of examples.

**Known limits:** the figure check confirms a number appears in a cited source, not that it means what the sentence says; it ignores figures without $ or %; citations are not checked sentence by sentence; calculation questions get inputs only until the Phase 5 calculation node; multihop retrieval is weak (all@5 0.167).

**Batch run:** `python -m eval.answers --label chain_v1` runs every eval question, caches model replies (`data/processed/llm_cache`, keyed on model and prompt), paces calls (30 s) and writes a JSON record plus a CSV with blank human-review columns to `eval/answers/`. Its `behaviour_ok` and `cites_expected` columns are screening aids, not quality scores.

**Next:** run it on the real model and review the answers; then the generation metrics baseline (faithfulness, relevance, correctness), with cached responses.

### E8 (2026-12-01): first answer run, `chain_v1`

All 35 questions, `openai/gpt-oss-120b` on Groq, dense top 5, 785 chunks. Record and review sheet in `eval/answers/`. No call errors. Status: 24 answered, 8 not found, 2 declined, 1 withheld. The automatic behaviour screen (22 yes, 5 no, 8 review) is not a quality score. Findings below are from reading the replies and spot-checking sources; **a full human review is still to do.**

| Cause | Questions | Finding |
|---|---|---|
| PDS fee table badly chunked | Q021, Q022 | AustralianSuper's MySuper Balanced fee summary (PDF page 8) is split into fragments with interleaved columns and no mention of the option name. The main fees were not retrieved: Q021 gave only minor fee facts, Q022 found nothing for AustralianSuper. Page-level retrieval scored these as hits. |
| No calculator yet | Q031, Q032, Q033, Q035 | Expected until Phase 5. Q031 also retrieved no tax-rate table. |
| Cash-rate history tables | Q019, Q025 | Old table chunks fill the top 5; no recent rows retrieved for "past 12 months" (needs a date-based lookup). Q025 may also be a corpus gap. |
| Wrong or unsafe wording that passed the checks | Q009, Q024, Q030 | Q009 says salary-sacrificed contributions are untaxed when contributed (the source says they are not assessable income; they are taxed in the fund). Q024 adds an uncited statement about tax on savings interest. Q030 gives 30% without saying the Medicare levy is excluded. |
| Routing and status labels | Q029, Q031, Q033 | Out-of-scope SMSF question answered; a calculation question labelled "declined"; a "couldn't find" reply with citations labelled "answered" (`rag/chain.check`). |
| Withheld | Q015 | The model derived a 20% deposit from an 80% LVR. Probably true, but it is model arithmetic, so withholding follows the rule. |

Behaving correctly: Q023 not found (no joining minimum appears in the extracted PDS text), Q027, Q028, Q034.

**Lesson:** the citation and figure checks do not test meaning, and page-level recall hid a broken table. **Next:** fix PDF fee-table extraction, then human review, then the Phase 5 agent (calculator, router).

### E9 (2026-12-10): PDF fee and tax tables fixed

**Cause of the E8 fee failure:** pdfplumber read the tables correctly, but `_looks_tabular` (meant to catch shaded text boxes) rejected any table with a cell over 300 characters, so a footnote turned a fee table into scrambled prose. Six real tables were affected: AustralianSuper's fee summary, fee example and contributions tax table; Hostplus's Balanced summary, fee summary and tax table.

**Fix:** tables with at least three multi-cell rows of mostly short cells are now kept (`_is_spanning_table`), rendered with the title as caption and merged labels carried down (`render_spanning_table`); tables starting "Example" are flagged `is_example`. At retrieval, finding one part of a split PDF table adds the other parts (`rag/retrievers.with_whole_tables`), because the administration fee part of the AustralianSuper table ranked 7th for Q021.

**Result:** 781 chunks, none over 512 tokens, web page chunks unchanged. Harness (`pds_table_fix`): recall@k unchanged, MRR 0.888 to 0.882 (Q010 rank 2 to 3). Q021's context now contains the $1 per week, 0.47% and 0.06% figures; **model answers not yet re-run.** Q022 still retrieves mostly Hostplus: it needs one search per fund (Phase 5 multihop).

### E10 (2026-12-10): LangGraph agent, multihop path

`rag/agent.py`: plan, retrieve, write. The model plans 1 to 3 searches; two searches take 8 chunks each (3 take 5), merged by turns. One search is identical to the linear chain, which is kept for comparison. Same answer prompt and code checks. `--agent` on `rag.ask` and `eval.answers`. Costs one extra model call per question; the two-fund prompt is about 16,700 characters.

**Why 8 per search:** searched alone, Hostplus's fee table ranks 7th, behind marketing and footnote text.

**Retrieval check for Q022 (hand-written searches, no model):** with full-question wording all four headline figures ($1 per week, 0.47%, $78.00, 0.83%) are retrieved; with the terse wording "Hostplus balanced option fees" the Hostplus figures are missed. The planner is told to write full questions, but this stays sensitive to wording. **Not yet run with the real planner or answer model.**

**Not built:** calculator, refuse and out-of-scope routes.

**First real run of Q022 (2026-12-10):** the planner wrote one full question per fund; the answer gave both funds' fee figures with correct citations, and named no winner. **One summary sentence is wrong:** it says AustralianSuper's administration fees are lower in dollar terms, but its fee is $52 plus 0.12% of the balance, so at $100,000 it is $172 against Hostplus's $129.28. The code checks cannot catch this (no new figure). Comparisons that depend on the balance need the calculator, or a prompt rule not to rank them.

**Multi-hop batch with the agent (2026-12-10, `eval/answers/20261210-123126_agent_multihop`).** 8 questions: 6 answered, 1 not found, 1 declined. The planner split only Q022 and Q024.
- Q022 now answers (was not found); one summary sentence about admin fees is wrong because it depends on balance.
- **Q025 is wrong:** it states the current cash rate is 4.75%, citing a 1993/1997 history-table chunk; the 30 Nov snapshot says 4.85%. The prompt rule (current rate only from "Current cash rate") was ignored, and the figure check passed because 4.75% is in the cited chunk. `behaviour_ok=yes` did not catch it. Needs a check in code.
- Q019 still not found (history chunks retrieved are old years). Q031 still needs the calculator.
- Q005, Q007, Q009 much as before; Q009 no longer says salary sacrifice is untaxed, but omits the 15% contributions tax.

**Fix for the wrong current rate (2026-12-10).** In code, not just the prompt: (1) questions about rates always get the current snapshot chunk as source [1] (`with_current_rate`); (2) an answer giving a "current" cash rate that differs from the snapshot is withheld (`wrong_current_rate`). Replaying the bad Q025 reply now withholds it. Also added to prompt rule 4: don't say which fee is higher when it depends on the balance (prompt only, not enforced). Not yet re-run with the model. Q019 (12-month history) is not fixed: search still returns old years.

Re-run with the model (`eval/answers/20261210-140552_rate_fix`), snapshot refreshed to the 8 Dec decision (4.85%, unchanged). Q022: the wrong "lower in dollar terms" sentence is gone and both funds' 3% cap is mentioned. Q025: now "not found", which is correct for this corpus: no processed chunk matched a search for borrowing capacity or lender assessment wording. Corpus gap, needs a source page.

### E11. Calculator path (2026-12-10)

`plan` can now route to `rag/calc.py` instead of searching. Five calculations: marginal rate, salary sacrifice saving, concessional cap room, repayment change, fee difference (Q030-Q033, Q035).
- The model only picks the calculation and copies inputs; an input not stated in the question is rejected, and the question falls back to the normal search path.
- Tax brackets, Medicare levy, contributions tax, cap and Division 293 threshold are parsed from the indexed ATO chunks. If the wording changes or this year's figure is missing, the answer is "not found".
- The answer text is written by code, not the model.
- Stated assumptions when not given: loan rate 6%, 30 years; super balance $50,000, return 7% (`rag/config.py`). Tax estimates leave out offsets (e.g. LITO), the low-income Medicare reduction and the surcharge.
- Checked against the real index with fixed inputs: $95k marginal 32% incl. levy; $10k sacrifice saves $1,700; $12k used leaves $20,500; 0.25% rise on $700k adds $113/month; 0.6% vs 1.2% over 10 years differs by $5,112.
- Not yet run with the real planner model.
- Q034 (LMI) deliberately has no calculation.

First run with the real planner (`eval/answers/20261210-142306_calculator`): Q030-Q033 and Q035 routed to the correct calculation with correct inputs; Q034 searched and said not found. **Q022 regressed:** the planner worded its search "fees for" instead of "annual fees on", moving Hostplus's fee table from rank 7 to 10 (cut-off 8), and the answer then claimed no other fees were listed. Fix: any hit in a PDF section now brings that section's tables (`with_section_tables`, replaces `with_whole_tables`). Offline, four wordings all retrieve both fee tables (15-20 chunks). Not yet re-run with the model. Q024 still words the FHSS tax treatment loosely ("taxed at 15% plus a 30% offset on release").

### Streamlit MVP (2026-12-17)

`app/streamlit_app.py` (page) and `app/render.py` (display logic, tested). It runs the agent with the calculator; the model and index load on the first question. Dollar signs are escaped for Streamlit's maths rendering. 15 questions per session, as the model is on Groq's free tier. A hosted key goes in Streamlit secrets as `GROQ_API_KEY`. **Not deployed yet:** `chroma_db/` (15 MB) is gitignored, so a host needs it committed (as section 8 planned) or rebuilt at start.
