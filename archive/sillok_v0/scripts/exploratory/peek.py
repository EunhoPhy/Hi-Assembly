import numpy as np, json, sys
R=sys.argv[1] if len(sys.argv)>1 else 'results'
S=np.load(f'{R}/era_scores.npz',allow_pickle=True); itos=list(S['itos']); null=np.load(f'{R}/null_tr.npy'); C=S['counts']
stoi={w:i for i,w in enumerate(itos)}
E=['E1','E2','E3','E4','E5','E6']; pairs=list(zip(E,E[1:]))+[('E1','E6')]
rank=np.argsort(-C.sum(0)); fr=np.empty_like(rank); fr[rank]=np.arange(len(rank))
for j,(a,b) in enumerate(pairs[:5]):
    k=f'{a}>{b}'; ia,ib=E.index(a),E.index(b)
    tr=S[f'tr_{k}']; ex=tr-null[:,j].mean(0)
    ok=(C[ia]>=60)&(C[ib]>=60)&(fr>=60)&np.array([len(w)==1 for w in itos])
    s=np.where(ok,ex,-np.inf); top=np.argsort(-s)[:25]
    print(k,' '.join(f"{itos[i]}{ex[i]:.2f}" for i in top))
for w in ['淸','邪','黨','錢','倭','服','洋','西']:
    i=stoi[w]; print(w,'n',C[:,i].astype(int).tolist(),'excess',[round(float(S[f"tr_{a}>{b}"][i]-null[:,j,i].mean()),2) for j,(a,b) in enumerate(pairs)])
