# NLP-Assisted Regulation-to-Requirement Traceability

Research source code accompanying the graduation thesis *NLP-Assisted Regulation-to-Requirement Traceability in State Capital Management Digital Transformation: A Case Study at NEO JSC*.

Author: Minh Huyen Tran — Digital Business, Foreign Trade University (2026).

## Overview

This project investigates how NLP can help business analysts find regulatory passages that may support a business requirement. The retrieval system ranks candidate passages; a human reviewer remains responsible for evaluating substantive support.

The frozen v2 experiment uses 35 requirements and 250 regulatory passages. It compares five configurations: seeded random retrieval, BM25, BGE-M3 dense retrieval, reciprocal rank fusion (BM25 + dense), and cross-encoder reranking of the dense top 20. The candidate pool contains 1,430 unique pairs.

## Repository contents

- `experiments/run_retrieval.py`: original retrieval and pooling script, including all five ranking configurations and generation of reviewer workbooks.
- `experiments/freeze_metadata.json`: recorded hashes and frozen input counts.
- `prototype/app.py`: original Streamlit interface with stored-ranking research mode, live BM25 working mode, review decisions and Excel export.
- `prototype/live_bm25.py`: original live lexical retrieval implementation.
- `prototype/requirements.txt`: original prototype dependencies.
- `docs/recorded_run_metadata.json`: recorded experimental settings and hashes (not a newly generated run).
- `requirements.txt`: dependency list assembled for this source package. It is not a tested lockfile.

The three Python source files are preserved byte-for-byte from the supplied research archives. The final metric and agreement calculation scripts were not supplied in those archives and are not included. No new evaluation is represented as original research.

## Data availability and access

This is a **source-only package**, not a standalone runnable distribution. The original input CSVs, ranking files, annotation workbooks, interview responses and internal project documents are intentionally not distributed here. Access to controlled research artifacts requires appropriate authorization. Do not upload those files to the repository without permission. The recorded hashes permit authorized users to verify the exact original snapshots locally.

## Local setup (Windows PowerShell)

From the repository root, with Python installed:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The recorded run used CPU, batch size 1, Python 3.13.12, seed 27112026 and the BAAI/bge-m3 and BAAI/bge-reranker-v2-m3 models. See the metadata for the recorded package versions. Exact model revisions were not pinned; a fresh environment may not reproduce neural scores exactly. The dependency list is not a guarantee of compatibility.

## Run the original retrieval experiment (authorized data required)

Place the exact original `queries.csv` and `passages.csv` next to `experiments/run_retrieval.py`. The script checks the recorded hashes and corpus size. Run from the repository root:

```powershell
python experiments/run_retrieval.py --mode check
python experiments/run_retrieval.py --mode lexical
python experiments/run_retrieval.py --mode all --device cpu --batch-size 1
```

The `all` mode downloads the model weights on first use, generates rankings and creates blank reviewer workbooks. Use a separate working copy and back up all existing research results before running it: rankings may be overwritten. Do not overwrite completed annotation files. The script will refuse to recreate reviewer workbooks that already exist. The script creates a candidate pool but does not calculate final retrieval metrics or Cohen's kappa.

## Run the prototype (authorized data required)

Create a local `prototype/data/` directory and place the authorized original `queries.csv`, `passages.csv`, and five original `*_ranking.csv` files inside it. The application requires these files in both modes. Install prototype dependencies and launch:

```powershell
python -m pip install -r prototype/requirements.txt
python -m streamlit run prototype/app.py
```

Research Mode displays precomputed rankings. BA Working Mode accepts a new requirement and runs live BM25; it does not execute neural inference for new requirements. Reviewers can accept, reject or mark a candidate uncertain, record a rationale, and export an Excel traceability matrix. Decisions are session-local. Accepted excerpts must occur in the stored text, which does not establish legal sufficiency.

## Research limitations

The reference set uses pooled judgments with partial human review. The prototype is a proof of concept, not a legal compliance tool or a production-ready system. This repository does not establish legal applicability, user productivity gains or independent usability validation.

## Citation

Cite the thesis and the specific repository commit or release once available. No public reuse license is granted by this package; publication and reuse depend on the rights holder's authorization.
