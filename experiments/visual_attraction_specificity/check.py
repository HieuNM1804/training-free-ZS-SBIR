import numpy as np,json,hashlib
from pathlib import Path
r=Path('ket-qua/anh-anh/P163');read=lambda p:json.loads(p.read_bytes());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for k,h in read(r/'lock.json')['files'].items():assert sha(Path(__file__).with_name(k))==h
s=read(r/'source.json');assert s['summary']==sha(Path(__file__).with_name('summary.py')) and s['sha']==sha(r/'observed.json')
z,h=read(r/'observed.json');assert h==s['actual'];a=np.array(z);assert a.shape==(25,10,18)
b=np.array(read(r.parent/'P162/observed.json')[1]);diff=a[:,:,:2]/4950-b[:,:,[1,0]]
B=np.random.default_rng(42).multinomial(25,[1/25]*25,size=10000);H=np.vstack([np.ones((1,25)),B]);ci=lambda x:np.round([x[0],*np.quantile(x[1:],[.025,.975])],7).tolist()
o={'cpu_delta_max':abs(diff).max((0,1)).tolist()}
for j,k in enumerate(['CLIP','FP','Psham','B10','VP','VQ','VV','A11','NP','P01']):
 t={}
 for i,label in [(2,'one'),(10,'all')]:
  n,fh,eh,d,de,df,hd,hh=(H@a[:,j,i:i+8]).T;re=1-de/d;rf=1-df/d
  t[label]=dict(hitF=ci(fh/n),hitE=ci(eh/n),R2F=ci(rf),R2E=ci(re),contrast=ci(rf-.5*re),cosDF=ci(hd/np.sqrt(d*hh)))
 o[k]=t
q=o['Psham']['one'];o['gates']=[q['hitF'][1]>.5,q['R2F'][1]>.5,q['contrast'][1]>0];print(o['gates'],o['cpu_delta_max']);print(o['Psham']);print(o['CLIP']);(r/'decision.json').write_bytes((json.dumps(o,indent=2)+'\n').encode())
