from pathlib import Path as P
import numpy as np,json,sys
r=P(__file__).parent;o=r/sys.argv[1];z=np.load(o/'paired.npz');s=json.loads((o/'summary.json').read_bytes());assert len(z['sketches'])==s['queries']
report={}
for i,k in enumerate(z['modes']):
 top=np.rint(100*z['p100'][:,i]).astype(int);second=z['hits200'][:,i]-top;ap=z['ap_all'][:,i]*100
 assert second.min()>=0 and second.max()<=100
 a=top>=90;b=a&(second<50);c=a&(ap<50);g=ap<10
 R=report[str(k)]=dict(N=len(ap),good_first100=int(a.sum()),good_then_lt50=int(b.sum()),good_then_AP_lt50=int(c.sum()),AP_lt10=int(g.sum()),first100=float(top.mean()),second100=float(second.mean()),avg_AP=float(ap.mean()),no_hits=int((z['hits200'][:,i]==0).sum()))
 if i in (0,1,17,19,33):print(k,list(R.values()))
(o/'head_loss.json').write_text(json.dumps(report,indent=2))
