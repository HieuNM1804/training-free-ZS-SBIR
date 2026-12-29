import numpy as np,hashlib,csv
from pathlib import Path
z=np.load('p7891.npz');assert z['code']==hashlib.sha256(Path('p789.py').read_bytes()).hexdigest();assert np.array_equal(z['ap'][:,1],np.load('p7851.npz')['ap'])
a,b=z['ap'][:,1:3].astype(float).T;u=z['p'][:,1:3].astype(float).T*200;assert abs(u-u.round()).max()<1e-4
h,j=u.round();assert np.array_equal(h==0,a==0) and np.array_equal(j==0,b==0);x=a*h;y=b*j;ok=(h*j)>0;q=1/h.clip(1);r=1/j.clip(1);D=b-a;num=.5*(y-x)*(q+r)*ok;den=.5*(y+x)*(r-q)*ok;cross=D*(~ok);assert abs(num+den+cross-D).max()<1e-10
cl=z['y'].repeat(2);assert np.array_equal(cl,np.arange(21).repeat(40));idx=np.random.default_rng(42).integers(21,size=(10000,21));out=[['group','n','measure','mean','lo','hi']]
for tag,m in [('all',a>=0),('partial',(a>0)&(a<.5)),('good',a>=.5)]:
 w=np.bincount(cl,weights=m)[idx].sum(1);print(tag,'n,AP improved,of which H fell,U fell',sum(m),sum(m&(D>0)),sum(m&(D>0)&(j<h)),sum(m&(D>0)&(y<x)))
 for name,v in [('AP',D),('U',num),('1/H',den),('cross',cross),('P200',(j-h)/200),('U200',(y-x)/200)]:
  t=np.bincount(cl,weights=v*m*100)[idx].sum(1);row=[tag,int(m.sum()),name,100*v[m].mean(),*np.percentile(t[w>0]/w[w>0],[2.5,97.5])];print(name,np.round(row[3:],4));out.append(row)
with open('results791.csv','w',newline='') as f:csv.writer(f).writerows(out)
