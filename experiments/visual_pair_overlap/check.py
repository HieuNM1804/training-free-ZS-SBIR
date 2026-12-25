from pathlib import Path
import hashlib,json,numpy as np
r=Path('ket-qua/anh-anh/P164');read=lambda p:json.loads(p.read_bytes());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for k,v in read(r/'lock.json')['files'].items():assert sha(Path(__file__).with_name(k))==v
s=read(r/'source.json');assert sha(r/'observed.json')==s['sha'] and s['summary']==sha(Path(__file__).with_name('summary.py'))
a,h=read(r/'observed.json');assert h==read(r.parent/'P163/source.json')['actual']==s['actual']==read(r/'lock.json')['actual']
z=np.array(a);prev=np.array(read(r.parent/'P163/observed.json')[0]);np.testing.assert_array_equal(z[:,:,10:],prev[:,:,10:]);assert (z[:,:,2]==z[:,:1,2]).all()and z[:,:,2].min()>0
B=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,[1/25]*25,size=10000)])
def ci(x):return np.round(100*np.array([x[0],*np.quantile(x[1:],[.025,.975])]),5).tolist()
ans={'N':int(z[:,0,2].sum()),'range':[float(z[:,0,2].min()),float(z[:,0,2].max())]}
for i,lab in [(2,'matched'),(10,'all')]:
 t=B@z[:,:,i+3];e=1-(B@z[:,:,i+4])/t;f=1-(B@z[:,:,i+5])/t
 u={k:dict(E=ci(e[:,j]),F=ci(f[:,j]),sign=ci((B@z[:,:,i+1])[:,j]/(B@z[:,:,i])[:,j]))for j,k in enumerate(['CLIP','FP','Psham','B10','VP','VQ','VV','A11','NP','P01'])}
 u['differences']=list(map(ci,[f[:,0]-f[:,2],e[:,2]-f[:,2],f[:,0]-f[:,8],f[:,8]-f[:,1]]));u['passed']=[row[1]>x for row,x in zip(u['differences'],[50,50,0,0])];ans[lab]=u
print(ans['N'],ans['range'],ans['matched'],ans['all']['differences']);(r/'decision.json').write_bytes((json.dumps(ans,indent=2)+'\n').encode())
