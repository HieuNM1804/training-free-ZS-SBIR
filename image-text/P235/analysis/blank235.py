from paired import *
from matched import g,Q,P,F
f=read();dot=f['DotR'];cos=f['CosR'];db=dot[:,2]==0;cb=cos[:,2]==0;d0=dot[:,0]-cos[:,0]
def profile(b):
 return dict(n=int(b.sum()),eligible=int((b&g).sum()),miss_query=int((b&g&~Q).sum()),miss_query_only=int((b&g&~Q&P).sum()),below20_visual=int((b&(f['Route'][:,2]<20)).sum()),ap_increase=int((b&(d0>0)).sum()),ap_decrease=int((b&(d0<0)).sum()),delta=float(d0[b].mean()),literal_qfp=int((b&g&F).sum()),literal_qfp_still_missing=int((b&g&~Q&~F).sum()),median_cos_hits=float(np.median(cos[b,2])))
result={name:profile(b)for name,b in [('dot',db),('cos',cb),('lost',db&~cb),('rescued',~db&cb),('both',db&cb)]}
assert result['lost']['n']==464 and result['lost']['ap_increase']==385
assert result['dot']['literal_qfp_still_missing']==917
(R/'blank_profile.json').write_text(json.dumps(result,indent=2));print(result)
