import numpy as np, pandas as pd, glob, os, sys
def lab(p): return open(p,encoding='utf-8').read().strip().strip('[]').split(',')
rows=[]
for cp in sorted(glob.glob('com_ruido/*/*/*.csv')):
    v=cp[len('com_ruido/'):-4]; lp=f'limpo/{v}.csv'
    if not os.path.exists(lp): rows.append((v,None)); continue
    pessoa=v.split('/')[0]
    c=pd.read_csv(cp); l=pd.read_csv(lp)
    tc=lab(cp[:-4]+'.txt'); tl=lab(lp[:-4]+'.txt')
    C=c.iloc[:,2:].values; L=l.iloc[:,2:].values
    D=np.abs(L[:,None,:]-C[None,:,:]).max(2)
    f=c.frame.values[D.argmin(1)]; m=D.min(1)
    nons=[j for j,x in enumerate(tc) if x!='*']
    n=min(len(nons),len(L))
    off=f[:n]-np.array(nons[:n])
    # robustez: modal offset
    vals,cnt=np.unique(off,return_counts=True)
    rows.append((v,dict(pessoa=pessoa,first=int(c.frame.iloc[0]),last=int(c.frame.iloc[-1]),nrows=len(c),nlab=len(tc),nl=len(L),nn=len(nons),med=float(np.median(off)),mode=int(vals[cnt.argmax()]),modefrac=cnt.max()/n,mdist=float(np.median(m)),sd=float(off.std()))))
df=pd.DataFrame([dict(video=v,**d) for v,d in rows if d]); df.to_csv('../offsets.csv',index=False)
print('sem limpo correspondente:',[v for v,d in rows if d is None][:5], sum(d is None for v,d in rows))
print(len(df))
