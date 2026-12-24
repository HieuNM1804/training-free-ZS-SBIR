"""Partial correlation within photo class, evaluation only. Preexisting roles include source by default."""
import contextlib,io
with contextlib.redirect_stdout(io.StringIO()):from roles import *
res={}
for sub,good in [('all',G/cnt[g]),('exclude',(G-U)/(cnt[g]-src))]:
 for h,typ in enumerate(['cosine','hits']):
  d={}
  for k,l in [(4,3),(5,3),(1,3),(2,0)]:
   rows=[]
   for c in range(25):
    take=g==c
    v=np.stack((good[h,l,take],B[h,l,take]),1);u=np.stack((good[h,k,take],B[h,k,take]),1)-v
    v-=v.mean(0);u-=u.mean(0);assert np.linalg.matrix_rank(v)==2
    Q,_=np.linalg.qr(v);w=u-Q@(Q.T@u);np.testing.assert_allclose(Q.T@w,0,atol=1.e-10)
    rows.append([np.corrcoef(*w.T)[0,1],*((w*w).sum(0)/(u*u).sum(0))])
   d[modes[k]]=np.array(rows);assert np.isfinite(d[modes[k]]).all()
  d['P-Q']=d['Pfix']-d['Qfix'];key=sub+'_'+typ;res[key]={}
  for m,t in d.items():
   v={f:ci(S@t[:,i]/S.sum(1)) for i,f in enumerate(['r','energy_positive','energy_negative'])};v['by_class']=t.tolist();res[key][m]=v
   if m in ('Pfix','Qfix','P-Q'):print(key,m,np.round([v['r']['mean'],*v['r']['ci'],v['energy_positive']['mean'],v['energy_negative']['mean']],4))
f=D/'partial_role_posthoc.json';b=json.dumps(res,indent=2).encode();assert not f.exists() or f.read_bytes()==b;f.write_bytes(b)
