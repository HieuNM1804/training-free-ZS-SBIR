from audit import *
rows=[['split','sample','n','P_route','P_same','P_other','dP_other','lo','hi','wins','classes','gain','damage','AP_other']]
for k in (0,1):
 p=A/f'precision277a/{k}';q=A.parent/f'P274/halves274a/{k}'
 if not (p/'checksums.json').exists():continue
 m,y,x=read(p);b,u,t=read(q);assert np.array_equal(y,u) and all(m[i]==b[i] for i in ['indices','psha','qsha','model','gallery','fold0'])
 def hal(d):return np.concatenate([np.load(d/f)['halves']for f,h in json.loads((d/'checksums.json').read_text())])*100
 z=hal(p);assert z.shape==(len(y),2,2,37) and np.max(abs(z[:,:,1]-hal(q)))<.001
 a=z[:,:,1,5:];v=z[:,:,0,5:];ix=a.argmax(2);base=z[:,:,0,1].mean(1)
 def choose(val,idx):return np.take_along_axis(val,idx[:,:,None],axis=2).mean((1,2))
 same=choose(v,ix);other=choose(v,ix[:,::-1]);ap=choose(a,ix[:,::-1]);
 for grp,g in [('all',y>=0),('hard',x[:,1,0]<20),('easy',x[:,1,0]>80)]:
  row=[k+1,grp,g.sum(),base[g].mean(),same[g].mean(),other[g].mean(),*ci((other-base)[g],y[g]),ap[g].mean()];rows.append(row);print(k+1,grp,np.round(row[3:9],2))
if len(rows)>1:table(A/'precision.csv',rows)
