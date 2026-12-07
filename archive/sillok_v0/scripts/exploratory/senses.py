import sys; sys.path.insert(0,'src')
import numpy as np
from corpus import *; from embed import *; from experiments import *
docs=load_jsonl('data/sillok_snippets.jsonl.gz'); tok=Tokenizer.fit(docs)
for d in docs: d['toks']=tok(d['text'])
stoi,itos,_=build_vocab(docs,None,20)
frame_weights(docs, lambda d: era_of(d['king_no']))
byp={e:[d for d in docs if era_of(d['king_no'])==e] for e in ERA_NAMES}
f=Fitted(byp,stoi,methods=('tr',))
V=f.tr.vecs
def glob(ws):
    xs=[np.mean([V[e][stoi[w]] for e in ERA_NAMES if f.counts[e][stoi[w]]>=20],0) for w in ws if w in stoi]
    g=np.mean(xs,0); return g/np.linalg.norm(g)
A={'polity':glob('虜胡倭使兵'),'purity':glob('白廉潔介節'),'office':glob('要顯選望職'),'place':glob('州縣郡道')}
for w in ['淸','邪','黨','錢','服']:
    i=stoi[w]
    print(w,[ (e, int(f.counts[e][i]), {k:round(float(V[e][i]@g),2) for k,g in A.items()}) for e in ERA_NAMES])
