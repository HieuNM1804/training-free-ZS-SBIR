from pathlib import Path
import numpy as np,csv
D=Path(__file__).resolve().parent
rows=[]
for i in (1,2):
    d=np.load(D.parent/f'P1095/words{i}.npz');x=np.load(D.parent/f'P1119/pair{i}.npz');a=np.load(D.parent/f'P1111/words{i}.npz')
    idx=np.flatnonzero(np.isin(d['idx'],x['idx']));np.testing.assert_array_equal(d['idx'][idx],x['idx'])
    r=x['rival'];assert np.all(a['y'][idx]!=r)
    e=100.-d['auc'][:,idx,r].astype(float)
    np.testing.assert_allclose(e[:,:,:2].mean(0),x['H'])
    states=(e>50).all(0).astype(int)-(e<50).all(0).astype(int)
    for b,name in [(14,'CLS11'),(29,'attention12'),(15,'CLS12'),(0,'CLIP'),(1,'FP')]:
        M=np.zeros((3,3),int);np.add.at(M,(states[:,14]+1,states[:,b]+1),1)
        assert M.sum()==[150,143][i-1]
        print(i,name,M.tolist(),M.sum(0))
        for j,k in enumerate(('true','ambiguous','rival')):rows.append([i,name,k,*M[j]])
    np.savez_compressed(D/f'flip{i}.npz',idx=x['idx'],rival=r,truth=x['truth'],rates=e,state=states)
with (D/'flips.csv').open('w',newline='')as f:
    w=csv.writer(f);w.writerow('split destination from_CLS11 true ambiguous rival'.split());w.writerows(rows)
