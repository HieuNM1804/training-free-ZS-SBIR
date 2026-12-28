from audit import *
from access import get,remote
import time
rows=[['split','group','n','base','sketch','gain_share','ap_loss','ap_below50','improve','harm']];contr=[['split','condition','AP','delta','lo','hi','wins','C','pos','neg']]
for k in range(2):
 f=A/str(k);f.mkdir(exist_ok=True);d=A.parent/'P288/rank288a'/str(k);m,y,x=read(d);mp=dict(zip(m['scores'],x.T));base=mp['DD'];z=np.load(d/'single.npz');a=np.column_stack([mp['sketch'],z['x'][:,::2]*100]);assert len(a)==len(y) and a.shape[1]==5
 root=f'/kaggle/working/rank288a/{k}/'
 get(root+'rank289.npz',f/'rank289.npz');r=np.load(f/'rank289.npz')['q'];assert sum((r>0)&(r<=5))==m['ranks']['q'][3]
 gains=a.mean(1)-base
 for lo,hi in [(-1,0),(1,1),(2,5),(6,32),(33,128),(129,512),(513,32875),(6,32875)]:
  t=(r>=lo)&(r<=hi);g=gains[t];v=base[t];row=[k+1,f'{lo}..{hi}',sum(t),v.mean(),a[t].mean(),g.sum()/len(y),(100-v).sum()/len(y),sum(v<50),np.maximum(g,0).sum()/len(y),np.minimum(g,0).sum()/len(y)];rows.append(row);print(row[:2],np.round(row[2:],2))
 for _ in range(10):
  s=remote(f"print((Path('{root}')/'control289.log').read_text()[-350:]);print(Path('{root}done289.json').exists())");print(s,flush=True)
  if 'True' in s or 'Error' in s:break
  time.sleep(12)
 get(root+'code289.npz',f/'code289.npz');z=np.load(f/'code289.npz');assert np.array_equal(y,z['y']);v=z['x'].astype('f8')*100
 for name,u in zip(['shared','erase_sketch','erase_both','fixed','sketch'],[*v.T,mp['fixed42'],mp['sketch']]):contr.append([k+1,name,u.mean(),*ci(u-base,y)])
table(A/'buckets.csv',rows);table(A/'controls.csv',contr)
