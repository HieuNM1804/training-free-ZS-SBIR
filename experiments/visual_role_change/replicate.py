import io,contextlib
with contextlib.redirect_stdout(io.StringIO()):from roles import *
prev=D.parent/'P122';cnts=[np.load(prev/f'obs{i}.npz')['counts'] for i in (0,1)];np.testing.assert_array_equal(sum(cnts),cnt);out={}
def byclass(x):return np.array([x[g==c].mean() for c in range(25)])
for i,j in [(4,3),(5,3),(1,3),(2,0)]:
 xs=[];ys=[];out[modes[i]]={}
 for h in [0,1]:
  q=files[h];x=(q['G'][0,i]-q['G'][0,j])/(cnts[h][g]);y=2*(q['B'][0,i]-q['B'][0,j]);xs.append(x-byclass(x)[g]);ys.append(y-byclass(y)[g]);
 for k,(x,y) in enumerate([(xs[0],ys[1]),(xs[1],ys[0]),(xs[0],xs[1]),(ys[0],ys[1])]):
  assert np.isfinite(x).all() and np.isfinite(y).all();r=byclass(x*y)/(byclass(x*x)*byclass(y*y))**.5
  m=ci(S@r/S.sum(1));out[modes[i]][['A_B','B_A','own','other'][k]]=m
 a1=byclass(xs[0]*xs[1]);a2=byclass(ys[0]*ys[1]);xy=byclass(xs[1]*ys[0]+xs[0]*ys[1]);assert (a1>0).all();q=1-(a1+a2-xy)/a1;out[modes[i]]['reduction']=ci(S@q/S.sum(1));print(modes[i],[(k,round(v['mean'],4),np.round(v['ci'],4).tolist()) for k,v in out[modes[i]].items()])
f=D/'replication_posthoc.json';buf=json.dumps(out,indent=2).encode();assert not f.exists() or f.read_bytes()==buf;f.write_bytes(buf)
