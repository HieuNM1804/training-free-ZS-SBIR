from audit import *
from access import remote,get
import time
names=['DD','native','pre_mlp12','cls11']+[s+z for s in ['raw','cls','patch','both']for z in ['8','9','10a','10','11a']]
rows=[['split','input','n','top5','top32','net_at5','tail','to5','to32','to512','oracle_gain32','moved_down','to512_same1']]
for k in range(2):
 p=A/str(k);p.mkdir(exist_ok=True);d=A.parent/'P288/rank288a'/str(k);m,y,x=read(d);a=np.load(d/'single.npz');gain=np.column_stack((x[:,list(m['scores']).index('sketch')],a['x'][:,::2]*100)).mean(1)-x[:,0]
 root=f'/kaggle/working/depth290a/{k}/'
 if not (p/'depth.npz').exists():
  for _ in range(20):
   s=remote(f"print(Path('{root}log').read_text()[-420:]);print(Path('{root}depth.npz').exists())");print(s,flush=True)
   if 'True' in s or 'Error' in s:break
   time.sleep(35)
  get(root+'depth.npz',p/'depth.npz');get(root+'encoded.json',p/'encoded.json')
 z=np.load(p/'depth.npz');r=z['r'];w=z['w'];base=r[:,0];valid=base>0;tail=base>512
 prev=np.load(A.parent/'P289'/str(k)/'rank289.npz')['q'];print(k,'drift',np.mean(base!=prev),sum((base>512)!=(prev>512)));assert np.mean(base!=prev)<.02
 for j,name in enumerate(names+['any']):
  v=r.min(1) if name=='any' else r[:,j];a=valid&(v<=5);b=valid&(base<=5);row=[k+1,name,sum(valid),sum(a),sum(valid&(v<=32)),int(sum(a))-int(sum(b)),sum(tail),sum(tail&a),sum(tail&(v<=32)),sum(tail&(v<=512)),gain[tail&(v<=32)].sum()/len(v),sum(b&~a),sum(tail&(v<=512)&(w[:,0]==w[:,min(j,23)])) if j<24 else -1];rows.append(row)
  if name in ['DD','native','pre_mlp12','cls10','patch10','any']:print(*row)
table(A/'results.csv',rows)
