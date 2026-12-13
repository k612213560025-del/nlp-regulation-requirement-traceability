import math, re, unicodedata
from collections import Counter

def tok(s):return re.findall(r'\w+',unicodedata.normalize('NFKC',s).lower())
def bm25(q,d):
 ts=[Counter(tok(x['legal_passage_text_frozen'])) for x in d]; ls=[sum(x.values()) for x in ts]; av=sum(ls)/len(ls);df=Counter(t for x in ts for t in x);n=len(d)
 return {x['requirement_id']:sorted([(y['passage_id'],sum(math.log(1+(n-df[t]+.5)/(df[t]+.5))*tf*2.5/(tf+1.5*(.25+.75*ls[i]/av)) for t in sorted(set(tok(x['query_text']))) if (tf:=ts[i].get(t,0)))) for i,y in enumerate(d)],key=lambda x:(-x[1],x[0])) for x in q}
