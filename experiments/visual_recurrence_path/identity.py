import io,contextlib
with contextlib.redirect_stdout(io.StringIO()):from study import *
from fetch import get
print(D.resolve(),names,rd(D/'decision.json')['scaled']['pass'])
def decompose(l,w):
 x=l/l.sum(2,keepdims=True);y=w/w.sum(2,keepdims=True);h=np.zeros_like(y)
 for c in range(25): h[:,:,g==c]=y[:,:,g==c].mean(2,keepdims=True)
 z=y-h;data={}
 for ref,target in [('NP','Qfix'),('NP','Pfix'),('Pfix','FP'),('Qfix','FP'),('CLIP','AR'),('AR','FP')]:
  i=names.index(ref);j=names.index(target);dx=x[j]-x[i];dz=z[j]-z[i];dy=y[j]-y[i]
  dot=lambda u,v:n*T@(u@v.T).ravel();terms=[dot(dx,z[i]),dot(x[i],dz),dot(dx,dz)]
  delta=dot(x[j],z[j])-dot(x[i],z[i]);np.testing.assert_allclose(sum(terms),delta,atol=1e-9)
  tv=lambda a:(S@np.abs(a).sum(1))/50
  data[ref+'_'+target]=dict(zip(['loss','frequency','interaction','total','tv_loss','tv_hits'],[*terms,delta,tv(dx),tv(dy)]))
 for ref,a,b in [('NP','Pfix','Qfix'),('FP','Qfix','Pfix')]:
  k,l=(ref+'_'+u if ref=='NP' else u+'_'+ref for u in (a,b));data[k+'-minus-'+l]={f:data[k][f]-data[l][f] for f in data[k]}
 return {k:{s:ci(v) for s,v in rec.items()} for k,rec in data.items()}
full=decompose(L,W);halves=[decompose(q['L']/q['counts'][None,:,None],q['W']/q['counts'][None,:,None]) for q in files]
for k,x in full.items():print(k,[(m,fmt(v)) for m,v in x.items()]);print('halves', [round(h[k]['interaction']['mean'],4) for h in halves]);
f=D/'id_shift_posthoc.json';buf=json.dumps(dict(full=full,alternating=halves),indent=2).encode();assert not f.exists() or f.read_bytes()==buf;f.write_bytes(buf)
try:print(get("import subprocess\nprint(json.dumps([os.getpid(),[(j.pid,j.poll()) for j in jobs122],subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader'],text=True)]))"))
except Exception as e:print(str(e)[-300:])
