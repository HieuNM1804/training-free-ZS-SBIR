from audit import *
rows=[['split','slice','n','raw','centered','sham','corrected','lost','gain','lo','hi','correct_mass','added_mass','lost_mass']]
for k in range(2):
 if not (A/f'{k}.npz').is_file():continue
 m,y,x=read(A.parent/'P288/rank288a'/str(k));z=np.load(A/f'{k}.npz');s=z['s'][:,0,:];ids=z['ids'];r=np.load(A.parent/'P289'/str(k)/'rank289.npz')['q'];g=np.load(A.parent/'P298'/f'{k}.npz')['x'][:,2].astype('f8')*100-x[:,0];n=len(y)
 # strictly diagnostic, even and odd disjoint class pools would leak between sketches. Leave-one-sketch-out mean (sample sum minus x) avoids own effect.
 bias=(s.sum(0,dtype='f8')-s)/(n-1);raw=ids[s.argmax(1)]==y;c=ids[(s-bias).argmax(1)]==y;sham=ids[(s-np.roll(bias,1,1)).argmax(1)]==y
 for tag,q in [('covered',r>0),('outside32',r>32),('outside512',r>512)]:
  row=[k+1,tag,sum(q),*[100*h[q].mean() for h in (raw,c,sham)],sum(q&c&~raw),sum(q&raw&~c),*ci((c.astype(int)-raw)[q]*100,y[q])[:3],np.mean(g*c*q),np.mean(g*c*~raw*q),np.mean(g*raw*~c*q)];print(k+1,tag,np.round(row[2:],3));rows.append(row)
table(A/'bias.csv',rows)
