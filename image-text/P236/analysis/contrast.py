from report import *
print(time.ctime(),[(str(p),p.stat().st_size) for p in R.glob('*/flips.json')]);print((R/'P236.html').stat().st_size)
for k in [0,1]:
 d=R/'linear'/str(k);p=R/str(k);names,y,x,h,v,ids,top=read(k);n=len(names);w=np.random.default_rng(42).multinomial(n,np.full(n,1/n),10000).astype(float)
 def ci(r):return np.round([r.mean(),*np.quantile(w@np.bincount(y,weights=r)/(w@np.bincount(y)),[.025,.975])],4).tolist()
 for j,(_,digest,_) in enumerate(readj(d/'segments.json')):assert sha((d/f'{j:02d}.npz').read_bytes())==digest
 z=np.concatenate([np.load(f)['x'].astype(float)for f in sorted(d.glob('[0-9]*.npz'))]);assert np.allclose(z[:,:,3]*200,z[:,:,4],atol=.001)
 res={}
 for col in (0,2):
  a=z[:,:,col]*100;g=a[:,1]-a[:,2];j=a[:,5]-a[:,6];res[col]=dict(contrast=ci(g-j),dot=ci(g),cos=ci(j),primary={i:ci(a[:,i]-a[:,i-i%4])for i in [1,2,5,6]});print(k,col,res[col]);
 yy=x[:,:,4];ap=100*x[:,:,2];t=v&~h[:,0];res['hard']={}
 for cut in (20,50,100,150):
  mask=t&(yy[:,1]<cut);res['hard'][cut]=[int(mask.sum()),(100-ap[mask,6]).sum()/(100-ap[:,6]).sum()*100,int((mask&(yy[:,6]==0)).sum())]
 print(res['hard']);res['dot_cos']=dict(ap=ci(ap[:,6]-ap[:,17]),blank=ci(100*((yy[:,6]==0).astype(float)-(yy[:,17]==0))),hits=ci(yy[:,6]-yy[:,17]));print(res['dot_cos']);(p/'contrast.json').write_text(json.dumps(res,indent=1))
print([(p.name,p.stat().st_size)for p in C.glob('*.md')]);print((C/'flipread.py').read_text('utf-8-sig')[-550:]);print(Path('training-free-ZS-SBIR/AGENTS.md').exists())
