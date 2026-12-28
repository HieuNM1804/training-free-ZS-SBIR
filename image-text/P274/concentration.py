from audit import *
rows=[['split','group','n','recall_first','first_precision','route_AP','route_P','same_AP','same_P','other_AP','other_P','retention','agrees','P_gain','lo','hi']]
for k in (0,1):
 p=A/f'halves274a/{k}';m,y,x=read(p);z=np.concatenate([np.load(p/f)['halves'] for f,h in json.loads((p/'checksums.json').read_text())])*100;a=z[:,:,5:];b=z[:,:,1].mean(1);ap=x[:,5:,0];P=x[:,5:,1];idx=ap.argmax(1);J=np.arange(len(y));ix=a.argmax(2);transfer=np.take_along_axis(a,ix[:,::-1,None],axis=2).mean((1,2));Q=P[J[:,None],ix].mean(1)
 for name,g in [('all',y>=0),('hard',x[:,1,0]<20),('correctable',ap.max(1)>x[:,1,0]+20),('easy',x[:,1,0]>80)]:
  pick=lambda t:t[g].mean();row=[k+1,name,int(g.sum()),*[pick(t)for t in (ap[:,0],P[:,0],b,x[:,1,1],a.max(2).mean(1),P[J,idx],transfer,Q)],pick(transfer-b)/pick(a.max(2).mean(1)-b),pick(ix[:,0]==ix[:,1]),*ci((Q-x[:,1,1])[g],y[g])[:3]];rows.append(row);print(row[:3],np.round(row[5:],2))
table(A/'precision_diagnostic.csv',rows)
