from pathlib import Path
from io import BytesIO
from datetime import datetime, timezone
import pandas as pd
import streamlit as st
from live_bm25 import bm25
import hashlib

ROOT = Path(__file__).resolve().parent / 'data'
MODELS = {'BGE-M3 + Reranker':'reranker','BM25':'bm25','BGE-M3 Dense':'dense','Hybrid RRF':'hybrid','Random baseline':'random'}
st.set_page_config(page_title='Legal Traceability | KLTN', layout='wide')
@st.cache_data
def load():
    q = pd.read_csv(ROOT/'queries.csv', keep_default_na=False)
    p = pd.read_csv(ROOT/'passages.csv', keep_default_na=False)
    r = pd.concat([pd.read_csv(ROOT/f'{m}_ranking.csv') for m in MODELS.values()], ignore_index=True)
    return q,p,r
q,p,r = load()
st.title('Regulation-to-Requirement Traceability')
st.caption('Research prototype • State capital management • NEO JSC case study')
st.info('Research mode: frozen rankings. BA working mode: live BM25 over the same 250 passages. Candidates are not legal conclusions; scores are not probabilities.')
with st.sidebar:
    st.header('Retrieval settings')
    mode = st.radio('Input mode', ['Research mode (35 frozen requirements)', 'BA working mode (new requirement)'])
    live = mode.startswith('BA working')
    reviewer = st.text_input('Reviewer ID (use a pseudonym)')
    st.caption('Top 5 candidates • local session only')
    st.metric('Frozen requirements',len(q)); st.metric('Legal passages',len(p))
    if not live:
        model = st.selectbox('Model', list(MODELS))
        rid = st.selectbox('Business requirement', q.requirement_id.tolist())
    else:
        st.caption('Model: BM25 (live lexical retrieval)')
if 'decisions' not in st.session_state: st.session_state.decisions={}
if live:
    with st.form('new_requirement'):
        new_id=st.text_input('New requirement ID',value='REQ-036')
        new_text=st.text_area('Business requirement / Nội dung yêu cầu',height=150)
        if st.form_submit_button('Search legal evidence'):
            clean_id=new_id.strip(); clean_text=new_text.strip()
            if not clean_id or not clean_text or clean_id.upper() in set(q.requirement_id.str.upper()):
                st.error('Enter non-empty text and a new ID not used by the frozen requirements.')
            else:
                st.session_state.live_query=(clean_id,clean_text)
    if 'live_query' not in st.session_state:
        st.caption('Enter a new requirement and search to see candidates.')
        rows=pd.DataFrame()
    else:
        rid,req=st.session_state.live_query
        code='bm25'; retrieval_mode='live_bm25'
        st.subheader(rid); st.write(req)
        scores=bm25([{'requirement_id':rid,'query_text':req}],p.to_dict('records'))[rid]
        rows=pd.DataFrame([{'passage_id':pid,'rank':i,'score':score} for i,(pid,score) in enumerate(scores[:5],1) if score>0]).merge(p,on='passage_id',validate='one_to_one') if any(score>0 for _,score in scores[:5]) else pd.DataFrame()
        if rows.empty: st.warning('No positive lexical match in this corpus. Rephrase or inspect the legal sources manually.')
        elif len(rows)<5: st.caption('Fewer than five positive lexical matches found.')
else:
    req = q.loc[q.requirement_id.eq(rid),'query_text'].iloc[0]
    st.subheader(rid); st.write(req)
    code=MODELS[model]; retrieval_mode='precomputed'
    rows=r.loc[r.model.eq(code)&r.requirement_id.eq(rid)].sort_values('rank').head(5).merge(p,on='passage_id',validate='one_to_one')
st.subheader('Top 5 legal candidates')
for row in rows.itertuples(index=False):
    key=hashlib.sha256(repr((reviewer.strip(),retrieval_mode,rid,req,code,row.passage_id)).encode()).hexdigest()
    with st.container(border=True):
        st.markdown(f'**#{row.rank} · {row.passage_id} · {row.legal_locator}**')
        if pd.notna(row.score): st.caption(f'Model score: {row.score:.4f} (not comparable across models)')
        st.write(row.original_text)
        with st.expander('Parent context / Ngữ cảnh'): st.write(row.parent_context)
        if row.source_url.startswith(('https://','http://')): st.link_button('Open source / Văn bản nguồn',row.source_url)
        with st.form('form_'+key):
            prev=st.session_state.decisions.get(key,{})
            opts=['Not reviewed','Accept','Reject','Uncertain']
            decision=st.radio('BA decision',opts,index=opts.index(prev.get('decision','Not reviewed')),horizontal=True)
            reason=st.text_area('Rationale / Lý do',value=prev.get('rationale',''))
            evidence=st.text_area('Evidence excerpt / Trích dẫn nguyên văn',value=prev.get('evidence_excerpt',''))
            if st.form_submit_button('Save decision'):
                if decision=='Not reviewed' or not reviewer.strip() or not reason.strip() or (decision=='Accept' and not evidence.strip()):
                    st.error('Enter reviewer ID, decision, rationale and evidence for Accept.')
                elif decision=='Accept' and ' '.join(evidence.split()) not in ' '.join(row.legal_passage_text_frozen.split()):
                    st.error('Accepted evidence must appear verbatim in the frozen passage/context.')
                else:
                    st.session_state.decisions[key]={'requirement_id':rid,'requirement_text':req,'passage_id':row.passage_id,'legal_locator':row.legal_locator,'source_url':row.source_url,'model':code,'rank':row.rank,'score':row.score,'decision':decision,'rationale':reason.strip(),'evidence_excerpt':evidence.strip(),'reviewer_id':reviewer.strip(),'review_time_utc':datetime.now(timezone.utc).isoformat(),'dataset_version':'v2.0','retrieval_mode':retrieval_mode}
                    st.success('Decision saved in this session.')
st.divider(); st.subheader('Traceability review log')
df=pd.DataFrame(st.session_state.decisions.values())
if df.empty: st.caption('No decisions saved yet.')
else:
    st.dataframe(df[['requirement_id','passage_id','model','rank','decision','reviewer_id']],hide_index=True)
    out=BytesIO()
    with pd.ExcelWriter(out,engine='openpyxl') as writer:
        # Prevent spreadsheet formula injection from free-text fields.
        safe=df.map(lambda x: "'"+x if isinstance(x,str) and x.startswith(('=','+','-','@','\t','\r')) else x)
        safe.to_excel(writer,sheet_name='Review_log',index=False)
        safe.loc[safe.decision.eq('Accept')].to_excel(writer,sheet_name='Accepted_links',index=False)
    st.download_button('Export traceability matrix (.xlsx)',out.getvalue(),'Traceability_Matrix.xlsx',mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')
    st.warning('Export before closing the app. Session decisions are not stored permanently.')
