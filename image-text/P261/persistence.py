from audit import *
rows=[['split','group','method','n','mAP','vs_first','lo','hi','won','C','up','down','vs_route','agreement','useful','bad']]
for k in (0,1):
 def fetch(n,job):
  p=A.parent/('P'+str(n))/job/str(k);m,y,x=read(p);z=np.concatenate([np.load(p/f)['tokens'] for f,_ in json.loads((p/'checksums.json').read_text())]);return m,y,x,z
 m,y,x,t=fetch(261,'word261a');u,v,a,token=fetch(258,'depth258a');assert np.array_equal(v,y) and all(m[f]==u[f] for f in ['model','qsha','psha','gallery']);r=np.arange(len(y));ap=x[:,5:,0];base=x[:,1,0];first=ap[:,0]
 print('IDs',k,(token[:,0,:]==t[:,:10]).mean());assert (token[:,0,:]==t[:,:10]).mean()>.99
 match=t[:,:,None,None]==token[:,None,1:,:];hit=match.any(-1);rank=np.where(match,np.arange(10)+1,11).min(-1)
 for name,g in [('all',base>=0),('hard',base<20),('mid',(base>=20)&(base<80)),('rest',base>=80)]:
  for tag,c in [('all',hit.sum(2)),('adjacent',-rank[:,:,0]),('novel',-hit.sum(2)),('ref',ap)]:
   best=c.argmax(1);val=ap[r,best];use=ap>=50;bad=ap<20;agree=hit.mean(-1)
   z=[k+1,name,tag,g.sum(),val[g].mean(),*ci((val-first)[g],y[g]),(val[g]-base[g]).mean(),(best[g]==0).mean(),agree[g][use[g]].mean(),agree[g][bad[g]].mean()];rows.append(z)
   if name!='rest':print(k+1,name,tag,np.round(z[4:8]+z[12:],3))
table(A/'persistence.csv',rows)
