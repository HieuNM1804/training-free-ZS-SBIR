from audit import *
from access import words
rows=[['split','group','n','AP','loss','covered','Qwrong','QP','QPB','other','best_one','potential','actual_y','delta_y']]
for k in range(2):
 p=A/'ordinal270a'/str(k);q=A.parent/f'P261/word261a/{k}';u,v,o=read(q);seq=lambda d,field:np.concatenate([np.load(d/f)[field] for f,h in json.loads((d/'checksums.json').read_text())]);w=np.array(words());t=seq(q,'tokens');a=w[t]==np.array(u['names'])[v,None];ix=np.where(a.any(1),a.argmax(1),32);names=np.isin(np.array(u['names'])[v],w);base=o[:,1,0];top=o[:,5:,0];best=top.max(1)
 if not(p/'checksums.json').exists():continue
 m,y,x=read(p);assert np.array_equal(y,v) and np.max(abs(x[:,1,0]-base))<.001
 f=100*seq(p,'debit').sum(1); f[base==0]=0
 for name,g in [('first',ix==0),('next',(ix>0)&(ix<32)),('miss',(ix==32)&names),('absent',~names),('all',ix>=0)]:
  n=len(y);d=f[g];Y=np.where(ix<32,top[np.arange(n),np.minimum(ix,31)],base);r=[k+1,name,int(g.sum()),base[g].mean(),(100-base[g]).sum()/n,d[:,:16].sum()/n,d[:,:8].sum()/n,d[:,12:16].sum()/n,d[:,14:16].sum()/n,d[:,15].sum()/n,best[g].mean(),np.maximum(0,best-base)[g].sum()/n,Y[g].mean(),(Y-base)[g].sum()/n];rows.append(r);print(*r[:3],np.round(r[3:],3))
if len(rows)>1:table(A/'capacity.csv',rows)
