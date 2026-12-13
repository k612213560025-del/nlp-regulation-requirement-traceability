"""Additional KLTN experiment: Hybrid RRF top 20 -> cross-encoder.
Keep beside run_retrieval.py. Original data/rankings are read only.
"""
import argparse
import json
import platform
import importlib.metadata as md
import time
from pathlib import Path
from run_retrieval import ROOT, OUT, MODELS, DEPTH, read, write, digest, inputs, load


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    ap.add_argument('--batch-size', type=int, default=1)
    a = ap.parse_args()
    q, d = inputs()
    meta = json.loads((OUT / 'run_metadata.json').read_text(encoding='utf-8'))
    for n, h in meta['input_hashes'].items():
        assert digest(ROOT / n) == h, f'Input changed: {n}'
    for n, h in meta['ranking_hashes'].items():
        assert digest(OUT / f'{n}_ranking.csv') == h, f'Ranking changed: {n}'
    assert DEPTH == meta['rerank_depth'] == 20
    hybrid = load('hybrid', q, d)
    label_file = ROOT / 'qrels_v2_1_reviewed.csv'
    labels = read(label_file)
    judgments = {(r['requirement_id'], r['passage_id']): int(r['label']) for r in labels}
    assert len(labels) == len(judgments) == 1430
    assert set(judgments.values()) == {0, 1} and sum(judgments.values()) == 85
    missing = [(k,p) for k, rr in hybrid.items() for p,_ in rr[:DEPTH] if (k,p) not in judgments]
    print(f'Input OK: {len(q)} queries, {len(d)} passages, {len(judgments)} judgments', flush=True)
    print(f'Hybrid top {DEPTH}: {len(q)*DEPTH} pairs; unjudged: {len(missing)}', flush=True)
    if missing:
        raise ValueError('Candidate pool has unjudged pairs; review before evaluation.')
    if a.check:
        return
    target = ROOT / 'hybrid_reranker_results'
    target.mkdir(exist_ok=True)
    ranking_file = target / 'hybrid_reranker_ranking.csv'
    if ranking_file.exists():
        raise FileExistsError('Output already exists; back it up before rerunning.')
    import numpy as np
    from sentence_transformers import CrossEncoder
    model_name = 'BAAI/bge-reranker-v2-m3'
    print('Loading cross-encoder...', flush=True)
    ce = CrossEncoder(model_name, max_length=512, device=a.device)
    dm = {x['passage_id']: x['legal_passage_text_frozen'] for x in d}
    results = {}
    started = time.perf_counter()
    for i, x in enumerate(q, 1):
        k = x['requirement_id']
        ids = [p for p,_ in hybrid[k][:DEPTH]]
        scores = np.asarray(ce.predict([(x['query_text'], dm[p]) for p in ids], batch_size=a.batch_size, show_progress_bar=False)).reshape(-1)
        assert len(scores) == len(ids) and np.isfinite(scores).all()
        results[k] = sorted(zip(ids, map(float, scores)), key=lambda x: (-x[1], x[0])) + [(p,None) for p,_ in hybrid[k][DEPTH:]]
        print(f'{i}/{len(q)} Reranked {k}', flush=True)
    rows = [dict(requirement_id=k,rank=i,passage_id=p,score=s,model='hybrid_reranker') for k,rr in results.items() for i,(p,s) in enumerate(rr,1)]
    assert len(rows) == 8750
    assert all((r['requirement_id'],r['passage_id']) in judgments for r in rows if r['rank'] <= 10)
    write(ranking_file, rows)
    info = dict(model=model_name, candidate_source='hybrid (RRF)', depth=DEPTH, rrf_k=meta['rrf_k'], max_length=512, device=a.device, batch_size=a.batch_size, python=platform.python_version(), packages={n:md.version(n) for n in ['numpy','torch','sentence-transformers']}, input_hashes=meta['input_hashes'], hybrid_ranking_sha256=digest(OUT/'hybrid_ranking.csv'), qrels_sha256=digest(label_file), ranking_sha256=digest(ranking_file), elapsed_seconds=round(time.perf_counter()-started,2), unjudged_top20=len(missing))
    (target/'hybrid_reranker_metadata.json').write_text(json.dumps(info,indent=2),encoding='utf8')
    print(f'DONE: {ranking_file}', flush=True)
    print('Send both files in hybrid_reranker_results for evaluation.', flush=True)

if __name__ == '__main__':
    main()
