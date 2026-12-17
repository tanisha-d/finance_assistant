# Australian Personal Finance RAG Assistant

Retrieval-augmented Q&A over Australian personal finance sources (ATO, ASIC
MoneySmart, RBA, super fund PDSs). Answers are grounded in dated source
documents, cited back to the paragraph, and labelled with the financial year
they apply to. General information only, not financial advice - see
PROJECT.md section 7.

**Status:** source discovery complete for ATO and MoneySmart; RBA cash rate
watcher built; fetch → extract → chunk → embed → Chroma pipeline built
(run it on your own machine: the dev sandbox cannot reach these sites or Hugging Face).

## Ask a question (RAG chain)

One-off setup: create a free account at https://console.groq.com, create an API key at
https://console.groq.com/keys, and put it in a file named `.env` in the project folder (gitignored):

```
GROQ_API_KEY=your_key_here
```

The free tier is rate limited. Questions and the retrieved page text are sent to Groq.

```bash
python -m rag.ask "What is the current cash rate?" --dry-run   # retrieval and prompt only, no key needed
python -m rag.ask "What is the current cash rate?" --debug     # real answer, plus chunks and raw model output
python -m rag.ask "How do AustralianSuper's and Hostplus's fees compare?" --agent --debug   # LangGraph agent
python -m rag.ask 'If I salary sacrifice $10k at a $95k income, how much tax do I save?' --agent   # calculator (single quotes keep the $)
python -m eval.answers --label chain_v1   # all eval questions -> review sheet in eval/answers/ (resumable)
```

## Web app

```bash
streamlit run app/streamlit_app.py
```

A chat page over the agent: example questions in the sidebar, a status badge per answer (answered, declined, not found, withheld), sources with the financial year, and a note on how the answer was produced. Needs the index (`chroma_db/`) and `GROQ_API_KEY` in `.env`. Limited to 15 questions per browser session because the model is on a free tier.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
python -m pytest -q
```

## Ingest pipeline

```bash
python -m ingest.run --only concessional --report   # one page: fetch, chunk, print a report
python -m ingest.run --report                       # every `include: true` page in config/discovered_*.yaml
less data/processed/chunks.jsonl                    # READ the chunks before embedding anything
python -m ingest.run --offline --index --embedder bge --reset   # embed + write Chroma (downloads ~440MB model once)
python -m eval.smoke --embedder bge -k 3            # eyeball top hits per eval question
```

Pages are cached in `data/raw/` (7 days), so chunking changes never re-hit the
sites. `--embedder hash` is an offline stand-in that only proves the plumbing;
never judge retrieval with it. Extraction profiles per site live in
`ingest/sites.py`; add a profile before adding a new site to a manifest.

## RBA cash rate watcher

```bash
python -m ingest.rba_watch --dry-run --force   # first run: check it parses the live page
python -m ingest.rba_watch --force             # seed data/rba/ with the current rate
python -m ingest.rba_watch --index             # upsert latest into Chroma
```

After that it runs itself via `.github/workflows/rba_watch.yml`.
See PROJECT.md section 3.

## Layout

```
config/                  source registry, discovered-URL manifests, RBA meeting dates
data/eval_questions.csv  golden dataset
data/rba/                RBA snapshots + decision history (committed by the workflow)
ingest/                  crawler, fetch, extract, chunking, run CLI, RBA watcher
rag/                     config + metadata schema, FY helpers, embeddings, Chroma store
eval/                    retrieval smoke test (harness comes next)
tests/                   offline tests
.github/workflows/       scheduled RBA watch
```

## Eval harness

```bash
python -m eval.harness --label baseline_800     # recall@k + MRR by tag, saved to eval/results/
python -m eval.harness --compare eval/results/A.json eval/results/B.json
python -m eval.harness --retriever hybrid --label hybrid      # dense (default) | bm25 | hybrid
python -m eval.baseline_split --persist-dir <temp dir>        # chunking control, then harness --persist-dir
```

Scores retrieval against `data/eval_answer_key_DRAFT.csv` (expected pages per question; review it before trusting the numbers).
Questions that cannot be scored yet are skipped and listed, not counted as failures. See PROJECT.md section 6.

`python -m ingest.rba_latest --force` points `config/sources.yaml` at the newest RBA decision statement and
Statement on Monetary Policy (`--dry-run` to preview). The scheduled workflow runs it on decision days.
It updates the registry only; those pages are not yet ingested.
