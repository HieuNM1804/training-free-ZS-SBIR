import numpy as np,csv,hashlib,json
from pathlib import Path
sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
rows=[['ext','bank','photo','effect','metric','value','lo','hi']];checks={}
for k,c in enumerate([25,21]):
 a=np.load(f'p897{k}.npz');b=np.load(f'../P871/p872{k}.npz');y=a['y'];assert str(a['code'])==sha('p897.py') and str(a['cache'])==str(b['cache']) and all(np.array_equal(a[s],b[s]) for s in ['y','idx']);assert (np.bincount(y)==40).all()
 ap=a['ap'].reshape(3,3,-1,6).astype(float)*100;err=abs(ap[1:]-b['scores'][:,:,0].reshape(len(y),2,6,6).transpose(1,2,0,3)[:,[0,3,5]]*100).max();assert err<.002
 checks[k]=[float(err),float(max(a['checks'])),float(a['ties'].mean()),float(a['ties'].mean(1).max())];print(k,checks[k]);assert checks[k][1]<2e-5
 A=np.stack([ap[:,:,y==i].mean(2) for i in range(c)],-1);M=a['cross'].reshape(3,3,2,6,c,c);F=a['totals'].reshape(3,3,2,6,c)[:,:,1];assert np.allclose(M,M.swapaxes(-1,-2));assert np.max(abs(a['totals'][:,0]-200))<1e-10
 W=np.eye(c)[np.random.default_rng(42).integers(c,size=(10000,c))].sum(1);W=np.vstack([np.ones(c),W]);B=W[:,:,None]*W[:,None,:];B[:,range(c),range(c)]=0;B/=B.sum((1,2))[:,None,None];H=np.einsum('rtcjab,hab->rtcjh',M,B,optimize=True)
 stats=np.stack([A@W.T/c,F@W.T/c,H[:,:,0],H[:,:,1]],2)
 for bank,x in zip(['V','601','32875','large-small','large-visual'],[*stats,stats[2]-stats[1],stats[2]-stats[0]]):
  for j,name in enumerate(['N50','N49','F49']):
   a0,cut,add,n,f,b0=x[j].transpose(1,0,2)
   opts=dict(N50=a0,F49=b0,N49=n,delete=n-a0,drop=(cut-a0+n-add)/2,redistribute=(add-a0+n-cut)/2,query=b0-n,route=x[2,:,5]-x[0,:,0]);
   for key,v in opts.items():
    for m,z in zip(['AP','errors','fixed','actual'],v):
     row=[k+1,bank,name,key,m,z[0],*np.percentile(z[1:],[2.5,97.5])];rows.append(row)
     if j==2 and key=='delete' and m in ['AP','fixed','actual']:print(bank,m,*np.round(row[-3:],4))
with open('effects897.csv','w',newline='')as f:csv.writer(f).writerows(rows)
Path('checks897.json').write_text(json.dumps(checks,indent=2))
