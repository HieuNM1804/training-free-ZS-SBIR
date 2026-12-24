import io,contextlib
with contextlib.redirect_stdout(io.StringIO()):from overlap import *
# condition on every pair of query classes and the class of each offending photograph
loss=L.sum(2,keepdims=True);tot=W.sum(2,keepdims=True);assert min(tot.ravel())>0 and min(loss.ravel())>0
J=(L/loss);V=(W-H)/tot
DIF={};K={};report={}
for i,k in enumerate(modes):
 for j,h in enumerate(modes):
  M=J[i]@V[j].T;K[i,j]=M;DIF[i,j]=measure(M)*len(g)/100
  if i==j:print(k,ci(DIF[i,j]));report[k]=dict(norm=ci(DIF[i,j]),false_count=tot[i,:,0].tolist())
for i,j in [(0,1),(1,2),(1,3),(1,4),(4,3)]:
 name=modes[i]+'-to-'+modes[j];report[name]={k:ci(DIF[i,i]-DIF[v]) for k,v in zip(('total','L','W'),[(j,j),(j,i),(i,j)])};print(name,report[name])
# Independent direct check using the per-class sum of centered quantities
for i in [0,1,3]:
 z=0
 for c in range(25):
  ids=np.flatnonzero(g==c);q=J[i][:,ids];v=W[i][:,ids]/tot[i];z=z+q@v.T-np.outer(q.sum(1),v.sum(1))/len(ids)
 np.testing.assert_allclose(z,K[i,i],atol=1.e-12)
file=D/'scale_posthoc.json';buf=json.dumps(report,indent=2).encode();assert not file.exists() or file.read_bytes()==buf;file.write_bytes(buf)
print('opportunities',tot.mean(1).ravel());print('time',__import__('datetime').datetime.now())
