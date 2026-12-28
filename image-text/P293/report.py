from audit import *
from access import get,remote
import time
rows=[['split','group','count','base','swap','name','displaced','gain_swap','gain_name','gain_disp','share_name','share_disp','diff','lo','hi']]
for k in [0,1]:
    f=A/f'{k}.npz';path=f'/kaggle/working/rank288a/{k}/'
    for _ in range(15):
        if f.exists():break
        s=remote(f"print(Path('{path}split293b.log').read_text()[-1200:])");print(s,flush=True)
        if 'Error' in s:raise RuntimeError('gpu')
        if 'done' in s:get(path+'split293b.npz',f);break
        time.sleep(12)
    m,y,X=read(A.parent/'P288/rank288a'/str(k));base=X[:,0];v=np.load(f);assert np.array_equal(y,v['y'])
    sw,name,disp=v['x'].astype('f8').T*100
    assert abs(sw-X[:,list(m['scores']).index('sketch')]).max()<1e-4
    r=np.load(A.parent/'P289'/str(k)/'rank289.npz')['q'];a=v['a'].ravel();assert np.all(a[r>5]>=0)
    for tag,h in [('all',r==r),('tail',r>512),('outside5',r>5),('low',(r>1)&(r<=5))]:
        mean=lambda v:(v*h).mean();at=lambda v:v[h].mean()
        u=mean(sw-base);w=mean(name-base);j=mean(disp-base)
        row=[k+1,tag,int(h.sum()),*[at(v) for v in [base,sw,name,disp]],u,w,j,(u+w-j)/2,(u+j-w)/2,*ci((name-disp)*h,y)[:3]];rows.append(row);print(tag,np.round(row[2:],4))
table(A/'components.csv',rows)

