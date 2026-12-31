from pathlib import Path
import numpy as np, csv, hashlib
D=Path(__file__).resolve().parent
R=D.parent
rows=[]
for i in [1,2]:
    b=np.load(R/f'P1095/words{i}.npz');c=np.load(R/f'P1111/words{i}.npz');p=np.load(R/f'P1052/p1052{i-1}.npz')
    np.testing.assert_array_equal(b['idx'],c['idx']);np.testing.assert_array_equal(b['src'],c['src'])
    y=c['y'];w=c['w'];ids=np.arange(len(y));C=len(w);np.testing.assert_array_equal(y,p['y'][c['idx']])
    A=p['ap'][:,0,[7,15,23,31]].astype(float)*100
    np.testing.assert_allclose(A.mean(0),[[53.414,59.186,76.442,76.251],[59.131,63.045,75.322,74.527]][i-1],atol=.001)
    a=A[c['idx']];v=np.where(w>=0,c['sketch'],-np.inf);assert ((v==v.max(2,keepdims=True)).sum(2)==1).all()
    hit=v.argmax(2)==y[:,None];v[ids,:,y]=-np.inf;pred=v.argmax(2);assert np.all(pred!=y[:,None])
    W=np.random.default_rng(42).multinomial(C,[1/C]*C,10000)
    for group,which,m in [('native',0,w[y]>=0),('miss',2,(w[y]>=0)&~hit[:,2])]:
        B=b['auc'][:,ids,pred[:,which],14];state=(B<50).all(0).astype(int)-(B>50).all(0).astype(int)
        if group=='miss':
            prev=np.load(R/f'P1121/flip{i}.npz');np.testing.assert_array_equal(prev['idx'],c['idx'][m]);np.testing.assert_array_equal(state[m],prev['state'][:,14])
        stats=[];out=[]
        for k,tag in enumerate(['correct','uncertain','rival']):
            j=m&(state==k-1);Y=y[j];n=int(j.sum());den=W@np.bincount(Y,minlength=C)
            for name,h in [('visual',0),('text',2)]:
                x,z=a[j,h:h+2].T;diff=z-x;t=W@np.bincount(Y,weights=diff,minlength=C)
                stats.append(t/np.where(den>0,den,np.nan)-diff.mean())
                out.append([i,group,tag,name,n,x.mean(),z.mean(),diff.mean(),sum(~hit[j,2]&hit[j,3]),sum(hit[j,2]&~hit[j,3])])
        boot=np.stack(stats,1);q=np.quantile(np.max(abs(boot[np.isfinite(boot).all(1)]),1),.975)
        for row in out:
            rows.append(row+[row[7]-q,row[7]+q]);print(*row[:5],np.round(rows[-1][5:],2))
with (D/'summary.csv').open('w',newline='')as f:
    t=csv.writer(f);t.writerow('split group cls11 readout n N49 F49 delta rescued broken lo hi'.split());t.writerows(rows)
