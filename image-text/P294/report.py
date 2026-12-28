from audit import *
from access import get,remote
import time
rows=[['split','rank','changed','tie','ap','tail_ap','tail_contribution','delta','lo','hi','wins','C','pos','neg']]
for k in [0,1]:
    f=A/f'{k}.npz';path=f'/kaggle/working/rank288a/{k}/'
    for _ in range(25):
        if f.exists():break
        s=remote(f"print(Path('{path}depth294.log').read_text()[-180:])");print(s,flush=True)
        if 'Error' in s:raise RuntimeError('gpu')
        if 'done' in s:get(path+'depth294.npz',f);break
        time.sleep(16)
    m,y,X=read(A.parent/'P288/rank288a'/str(k));base=X[:,0];v=np.load(f);assert np.array_equal(y,v['y'])
    r=np.load(A.parent/'P289'/str(k)/'rank289.npz')['q'];tail=r>512
    for rank,(chg,tie),ap in zip(v['r'],v['stats'],v['x'].astype('f8').T*100):
        row=[k+1,int(rank),int(chg),int(tie),ap.mean(),ap[tail].mean(),(ap-base)[tail].sum()/len(y),*ci(ap-base,y)]
        rows.append(row);print('result',np.round(row[:10],4))
table(A/'boundaries.csv',rows)
