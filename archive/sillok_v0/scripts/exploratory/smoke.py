import sys, time; sys.path.insert(0,'src')
import numpy as np
from corpus import *; from embed import *; from gold import *
docs=load_jsonl('data/sillok_snippets.jsonl.gz')
stoi,itos,cnt=build_vocab(docs,20); V=len(itos); print('V',V)
byp={e:[d for d in docs if era_of(d['king_no'])==e] for e in ERA_NAMES}
t=time.time(); tr=TemporalReferencing(dim=100,window=3).fit(byp,stoi); print('TR',time.time()-t)
t=time.time(); ps=PeriodSVD(dim=100,window=3).fit(byp,stoi); al=align_chain(ps); print('PS',time.time()-t)
for w in ['淸','汗','黨','錢','邪','西','山','水']:
    i=stoi[w]
    print('==',w,[int(tr.counts[e][i]) for e in ERA_NAMES])
    for e in ERA_NAMES:
        valid=tr.counts[e]>=20
        nb,_=neighbours(tr.vecs[e],i,10,valid)
        nb2,_=neighbours(al[e],i,10,ps.counts[e]>=20)
        print(e,'TR:',''.join(itos[j] for j in nb),' PS:',''.join(itos[j] for j in nb2))
