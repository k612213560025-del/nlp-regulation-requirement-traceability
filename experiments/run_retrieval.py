import argparse,csv,json,hashlib,math,re,unicodedata,random,platform,sys
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'private_results'
MODELS=['random','bm25','dense','hybrid','reranker']
SEED=27112026
DEPTH=20
RRF_K=60

def read(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(p,rows,fields=None):
 with p.open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields or list(rows[0]));w.writeheader();w.writerows(rows)
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def inputs():
 meta=json.loads((ROOT/'freeze_metadata.json').read_text(encoding='utf8'))
 for n,h in meta['sha256'].items():assert digest(ROOT/n)==h, f'Input changed: {n}'
 q=read(ROOT/'queries.csv');d=read(ROOT/'passages.csv')
 assert len(q)==35 and len(d)==250
 assert len({x['requirement_id'] for x in q})==35 and len({x['passage_id'] for x in d})==250
 assert all(x['query_text'].strip() for x in q) and all(x['original_text'].strip() for x in d)
 return q,d

def tok(s):return re.findall(r'\w+',unicodedata.normalize('NFKC',s).lower())
def bm25(q,d):
 ts=[Counter(tok(x['legal_passage_text_frozen'])) for x in d]; ls=[sum(x.values()) for x in ts]; av=sum(ls)/len(ls);df=Counter(t for x in ts for t in x);n=len(d)
 return {x['requirement_id']:sorted([(y['passage_id'],sum(math.log(1+(n-df[t]+.5)/(df[t]+.5))*tf*2.5/(tf+1.5*(.25+.75*ls[i]/av)) for t in sorted(set(tok(x['query_text']))) if (tf:=ts[i].get(t,0)))) for i,y in enumerate(d)],key=lambda x:(-x[1],x[0])) for x in q}
def save(name,r):
 write(OUT/f'{name}_ranking.csv',[dict(requirement_id=q,rank=i,passage_id=p,score=s,model=name) for q,rr in r.items() for i,(p,s) in enumerate(rr,1)])
def load(name,q,d):
 rows=read(OUT/f'{name}_ranking.csv'); r={x['requirement_id']:[] for x in q}
 for x in rows:r[x['requirement_id']].append(x)
 expected={x['passage_id'] for x in d}
 for k,rr in r.items():
  rr.sort(key=lambda x:int(x['rank']));assert [int(x['rank']) for x in rr]==list(range(1,len(d)+1));assert {x['passage_id'] for x in rr}==expected
  r[k]=[(x['passage_id'],float(x['score']) if x['score'] else None) for x in rr]
 return r

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=['check','lexical','all','pool'],default='check');ap.add_argument('--device',default='cpu',choices=['cpu','cuda']);ap.add_argument('--batch-size',type=int,default=4);a=ap.parse_args();q,d=inputs();print('Input OK: 35 queries, 250 passages; no qrels loaded.')
 if a.mode=='check':return
 OUT.mkdir(exist_ok=True)
 if a.mode in ('lexical','all'):
  b=bm25(q,d);save('bm25',b);rng=random.Random(SEED);r={}
  for x in q:
   ids=sorted(y['passage_id'] for y in d);rng.shuffle(ids);r[x['requirement_id']]=[(p,None) for p in ids]
  save('random',r);print('BM25 and random saved.')
  if a.mode=='lexical':return
  import numpy as np
  import torch
  from sentence_transformers import SentenceTransformer,CrossEncoder
  model=SentenceTransformer('BAAI/bge-m3',device=a.device)
  texts=[x['legal_passage_text_frozen'] for x in d];qt=[x['query_text'] for x in q]
  de=model.encode(texts,batch_size=a.batch_size,normalize_embeddings=True,show_progress_bar=True);qe=model.encode(qt,batch_size=a.batch_size,normalize_embeddings=True,show_progress_bar=True);sim=qe@de.T;assert np.isfinite(sim).all()
  dense={x['requirement_id']:sorted([(y['passage_id'],float(sim[i,j])) for j,y in enumerate(d)],key=lambda x:(-x[1],x[0])) for i,x in enumerate(q)};save('dense',dense)
  hybrid={}
  for k in dense:
   sc=Counter()
   for rr in (b[k],dense[k]):
    for i,(p,_) in enumerate(rr,1):sc[p]+=1/(RRF_K+i)
   hybrid[k]=sorted(sc.items(),key=lambda x:(-x[1],x[0]))
  save('hybrid',hybrid);del model
  if a.device=='cuda':torch.cuda.empty_cache()
  ce=CrossEncoder('BAAI/bge-reranker-v2-m3',max_length=512,device=a.device);dm={x['passage_id']:x['legal_passage_text_frozen'] for x in d};rr={}
  for x in q:
   k=x['requirement_id'];ids=[p for p,_ in dense[k][:DEPTH]];scores=np.asarray(ce.predict([(x['query_text'],dm[p]) for p in ids],batch_size=a.batch_size,show_progress_bar=False)).reshape(-1);assert len(scores)==len(ids) and np.isfinite(scores).all();rr[k]=sorted(zip(ids,map(float,scores)),key=lambda x:(-x[1],x[0]))+[(p,None) for p,_ in dense[k][DEPTH:]];print('Reranked',k,flush=True)
  save('reranker',rr)
  import importlib.metadata as md
  (OUT/'run_metadata.json').write_text(json.dumps(dict(seed=SEED,pool_depth=DEPTH,random_depth=10,rrf_k=RRF_K,rerank_depth=DEPTH,device=a.device,batch_size=a.batch_size,python=platform.python_version(),packages={n:md.version(n) for n in ['numpy','torch','sentence-transformers']},models=['BAAI/bge-m3','BAAI/bge-reranker-v2-m3'],input_hashes={n:digest(ROOT/n) for n in ['queries.csv','passages.csv']},ranking_hashes={n:digest(OUT/f'{n}_ranking.csv') for n in MODELS}),indent=2),encoding='utf8')
 if a.mode in ('all','pool'):pool(q,d)

def pool(q,d):
 meta=json.loads((OUT/'run_metadata.json').read_text(encoding='utf8'))
 for n,h in meta['input_hashes'].items():assert digest(ROOT/n)==h
 for n,h in meta['ranking_hashes'].items():assert digest(OUT/f'{n}_ranking.csv')==h
 ranks={m:load(m,q,d) for m in MODELS};qm={x['requirement_id']:x['query_text'] for x in q};dm={x['passage_id']:x for x in d};pool={}
 for m,r in ranks.items():
  for k,rr in r.items():
   for p,_ in rr[:10 if m=='random' else DEPTH]:pool.setdefault((k,p),[]).append(m)
 rows=[dict(pair_id=k+'_'+p,requirement_id=k,passage_id=p,included_by=';'.join(ms),random_sample='Yes' if 'random' in ms else 'No',seed=SEED,pool_version='v2.0') for (k,p),ms in sorted(pool.items())];write(OUT/'Pool_Private.csv',rows)
 # Separate, randomized blind sheets; no model metadata. Sample 20% without replacement.
 pairs=sorted(pool);rng=random.Random(SEED+1);sample=rng.sample(pairs,math.ceil(.2*len(pairs)));rng.shuffle(pairs);rng.shuffle(sample)
 from openpyxl import Workbook
 from openpyxl.styles import Font,PatternFill,Alignment
 from openpyxl.worksheet.datavalidation import DataValidation
 from openpyxl.utils import get_column_letter
 for name,ps in [('A',pairs),('B',sample)]:
  path=ROOT/f'Reviewer_{name}.xlsx'
  if path.exists():raise FileExistsError(f'{path.name} exists. Move it to a safe backup before recreating; annotations must not be overwritten.')
  w=Workbook();s=w.active;s.title='Annotation';fields=['pair_id','requirement_id','passage_id','requirement_text','original_text','parent_context','legal_locator','source_url','label','support_scope','evidence_excerpt','rationale','uncertainty','reviewer_id','review_date','rubric_version'];s.append(fields)
  for k,p in ps:
   x=dm[p];s.append([k+'_'+p,k,p,qm[k],x['original_text'],x['parent_context'],x['legal_locator'],x['source_url'],None,None,None,None,None,name,None,'2.0'])
  s.freeze_panes='D2';s.auto_filter.ref=s.dimensions
  for c in s[1]:c.font=Font(bold=True,color='FFFFFF');c.fill=PatternFill('solid',fgColor='234D70');c.alignment=Alignment(wrap_text=True)
  for i,width in enumerate([24,14,13,65,85,70,35,40,12,22,60,60,15,14,16,16],1):s.column_dimensions[get_column_letter(i)].width=width
  for row in s.iter_rows(min_row=2):
   s.row_dimensions[row[0].row].height=100
   for c in row:c.alignment=Alignment(vertical='top',wrap_text=True)
  for col,opts in [('I','0,1'),('J','Full Support,Partial Support,Context Only,No Support,Uncertain'),('M','Yes,No')]:
   dv=DataValidation(type='list',formula1='"'+opts+'"',allow_blank=True);dv.showErrorMessage=True;s.add_data_validation(dv);dv.add(f'{col}2:{col}{s.max_row}')
  w.save(path)
 print(f'Pool: {len(pairs)} pairs; Reviewer B: {len(sample)} pairs. No labels assigned.')
if __name__=='__main__':main()
