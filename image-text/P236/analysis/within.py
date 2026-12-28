from study import *
def paired(k):
 p=R/str(k);md=json.loads((p/'done.json').read_text());info=json.loads((p/'source.json').read_text());assert all(md[key]==info[key]for key in ['gallery','model','qsha','psha'])
 names,y,x,h,v,ids,top=read(k);z=np.load(p/'source.npz');src=z['src'].astype(int);assert np.all(z['py'][src]==y)
 if k==0:assert (src==np.load(D/'P235/match.npy')).all()
 wd=words();target=np.array([wd.index(n) if n in wd else -1 for n in names])[y];q=h[:,[0,8,10]];f=(z['tokens'][src]==target[:,None,None]).any(2)
 def ci(a,y):
  _,i=np.unique(y,return_inverse=True);m=i.max()+1;w=np.random.default_rng(42).multinomial(m,np.full(m,1/m),10000)
  return np.round([a.mean(),*np.quantile(w@np.bincount(i,weights=a)/(w@np.bincount(i)),[.025,.975])],4).tolist()
 t={}
 for j,key in enumerate(['drawing','sketch','photo']):
  t[key]=dict(q=100*q[v,j].mean(),p=100*f[v,j].mean(),gap=ci((1.*f[v,j]-q[v,j])*100,y[v]))
 a=100*x[:,:,2];nc=[0,1,4,5,6,10,13,14,16,17,21,24,25,27];g=v&q[:,0];b=v&~q[:,0];m=np.bincount(src[g],minlength=md['n']);l=np.bincount(src[b],minlength=md['n']);u=(m*l)>0
 def within(i):
  def mean(mask,num):return np.bincount(src[mask],weights=a[mask,i],minlength=len(m))[u]/num[u]
  return mean(g,m)-mean(b,l)
 out={M[i]:ci(within(i),z['py'][u])for i in nc};out.update({M[i]+'-VRoute':ci(within(i)-within(1),z['py'][u])for i in nc})
 r=dict(prompts=t,sources=int(u.sum()),within=out);(p/'paired.json').write_text(json.dumps(r,indent=1));return r
