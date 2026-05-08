# R02Pro Tutor — Proof of Concept

A retrieval-augmented R coding tutor grounded in [*R Programming: Zero to Pro*](https://r02pro.github.io/) (R02Pro), built on the NYU Portkey AI Gateway.

This is a **proof of concept** for the [NYU AI in Education Seed Grant](https://sites.google.com/nyu.edu/seed-grants-call/home) application. It demonstrates an end-to-end pipeline: ingest the R02Pro `.Rmd` source, build a FAISS vector index, retrieve relevant sections, and generate three modes of tutor response (direct, Socratic, error explanation), all routed through NYU-provided models. Productionization (telemetry, FERPA-compliant deployment, sandbox isolation, course integration) is Summer 2026 work, contingent on the seed grant.

**Live demo:** [https://yangfengstat.github.io/assets/html/r02pro-tutor-demo.html](https://yangfengstat.github.io/assets/html/r02pro-tutor-demo.html)

## Quick start

```bash
git clone https://github.com/yangfengstat/r02pro-tutor-poc
cd r02pro-tutor-poc

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Set your Portkey API key
export PORTKEY_API_KEY="..."

# Get the R02Pro source (the book). Adjust the destination path if you
# already have a local copy.
git clone https://github.com/yangfengstat/r02pro_source ../r02pro_source

# 1. Parse R02Pro .Rmd files into chunks (writes chunks.json)
python ingest.py --source ../r02pro_source

# 2. Embed chunks via Portkey, build FAISS index (writes index/)
python build_index.py

# 3. Run the canonical demo (writes demo.md)
python demo.py

# 4. (Optional) Convert demo.md to a self-contained styled demo.html
python publish.py
```

## Files

| File | Purpose |
|---|---|
| `config.py` | Shared constants (model slugs, gateway URL, chunking parameters) |
| `ingest.py` | Parse `.Rmd` files, strip YAML/knitr noise, chunk by section, write `chunks.json` |
| `build_index.py` | Embed chunks via Portkey `text-embedding-3-small`, build FAISS index |
| `tutor.py` | `Tutor` class with `ask(query, mode)` API; three modes: `direct`, `socratic`, `explain_error` |
| `demo.py` | Run 10 canonical course questions through the tutor and write `demo.md` |
| `publish.py` | Convert `demo.md` to a self-contained `demo.html` for static hosting |
| `prompts/` | System prompt templates for each mode |

## Stack

- **Python** 3.11
- **NYU Portkey AI Gateway** (`https://ai-gateway.apps.cloud.rt.nyu.edu/v1`)
- **Embeddings:** `@text-embedding-3-small/text-embedding-3-small` (Azure OpenAI via Portkey)
- **Generation:** `@gpt-4o/gpt-4o` (Azure OpenAI via Portkey)
- **Vector store:** FAISS, in-memory `IndexFlatIP`

## Rate limit notes (NYU dev tenant)

The NYU AI Gateway dev tenant has a tight RPM cap on text-embedding-3-small (empirically around 10 RPM, with bursts triggering 429s for ~20 seconds). The defaults in `build_index.py` and `demo.py` are tuned to stay under this:

- `build_index.py --inter-batch-sleep 6` (10 RPM target)
- `demo.py` INTER_CALL_SLEEP = 4 seconds (15 RPM upper bound, bursts fine)

Both scripts also retry on 429 with a 20 second floor and adaptive throttling. If a future production-tier Azure deployment is provided, lower `--inter-batch-sleep` and `INTER_CALL_SLEEP` accordingly.

A clean indexing run takes about 2.5 to 3 minutes. The demo run takes about 2 minutes.

## Limitations

This is a proof of concept, not a deployed system.
- No authentication, telemetry, or session management.
- No FERPA-compliant data handling beyond not logging student input.
- No R sandbox integration (planned for the funded build).
- Prompt templates are first-pass and have not been iterated against student feedback.
- No evaluation. Demo examples are illustrative, not benchmarked.
