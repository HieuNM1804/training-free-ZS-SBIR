from data236 import *
def cross():
 sets=json.loads((R/'sets.json').read_text());a,b=[read(k) for k in range(2)];out={}
 for k in [0,1]:
  md=json.loads((R/str(k)/'done.json').read_text()); assert all(sets[k][f][0]==md[h] for f,h in [('sketch','qsha'),('photo','psha')]);assert all(sets[0][f][1]==sets[1][f][1] for f in sets[0])
 for n in [*sets[0]['sketch'][1],'all']:
  def subset(d):
   names,y,x,h,v,ids,top=d;m=np.isin(np.array(names)[y],list(sets[0]['sketch'][1]) if n=='all' else [n]);return x[m],ids[m],np.array(names)[y][m],top[m]
  x,i,u,p=subset(a);z,j,v,q=subset(b);assert (u==v).all() and np.array_equal(i,j)
  t=out[n]=dict(n=len(x),same_tokens=True)
  for s in [0,1,6,10,14,17]:
   e=x[:,s,4]==0;f=z[:,s,4]==0;d=100*(z[:,s,2]-x[:,s,2]);t[M[s]]=dict(ext1=100*x[:,s,2].mean(),ext2=100*z[:,s,2].mean(),absD=np.abs(d).mean(),lost=int((~e&f).sum()),gain=int((e&~f).sum()),both=int((e&f).sum()),strong_drop=int(((x[:,s,4]>=100)&f).sum()),strong_rise=int((e&(z[:,s,4]>=100)).sum()))
 (R/'shared.json').write_text(json.dumps(out,indent=1));return out
