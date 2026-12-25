from pathlib import Path
import hashlib,numpy as np,json
r=Path('ket-qua/anh-anh/P165');h=lambda f:hashlib.sha256(f.read_bytes()).hexdigest();read=lambda f:json.loads(f.read_bytes())
for f,v in read(r/'lock.json')['files'].items():assert h(Path(__file__).with_name(f))==v
f=r/'agg.npz';assert [f.stat().st_size,h(f)]==read(r/'source.json');z=np.load(f)['data'];assert z.shape==(300,6,4,5)
i,j=np.triu_indices(25,1);b=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,[1/25]*25,10000)]);W=b[:,i]*b[:,j];ci=lambda a:np.round([a[0],*np.quantile(a[1:],[.025,.975])],6).tolist();o={}
for l,k in enumerate(['all','CLIP','Psham','sure','sureCLIP','surePsham']):
 n,d,e,x,c=[W@z[:,l,:,col]for col in range(5)];assert min(n.flat)>0 and min(d.flat)>0
 v=100*(1-e/d);diff=[v[:,0]-v[:,3],v[:,0]-v[:,1],v[:,1]-v[:,2]]
 o[k]=dict(N=int(n[0,0]),R=list(map(ci,v.T)),both=list(map(ci,(100*x/n).T)),delta=list(map(ci,diff)))
o['pass']=[min(o['all']['R'][0][1],o['all']['delta'][0][1])>50,min(t[1]for t in o['CLIP']['delta'][1:])>0,o['Psham']['R'][3][2]<50]
(r/'decision.json').write_bytes((json.dumps(o,indent=2)+'\n').encode());print(o)
