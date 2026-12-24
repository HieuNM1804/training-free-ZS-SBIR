"""Paired side differences and rank reversals from completed P113b evaluation only."""
from report import *
meta,z=load();b=Bootstrap(z['class_ids']);out={}
for key in ('ap_all','ap200','hits200'):
    x=z[key].astype(float)*(1 if key=='hits200' else 100)
    a=x[:,10]-x[:,8];q=x[:,9]-x[:,7];pm=x[:,1]-x[:,10];qm=x[:,1]-x[:,9]
    y={'attn_photo':a,'attn_sketch':q,'P_minus_Q_attention':a-q,'P_minus_Q_mlp':pm-qm,'P_minus_Q_net':a+pm-q-qm,'attn_coupling':x[:,5]-x[:,4]-a-q,'P_minus_Q_net_vs_native':x[:,8]-x[:,7]}
    np.testing.assert_allclose(y['P_minus_Q_net'],-y.pop('P_minus_Q_net_vs_native'),atol=1e-9)
    out[key]={}
    for k,d in y.items():
        r=b.ci(b.total(d));t=b.total(d)/b.weight
        r['class_means']=dict(zip(meta['classes'],t));r['negative']=[n for n,v in r['class_means'].items() if v<0];r['n_queries_down']=(d<0).sum();out[key][k]=r
        print(key,k,round(r['mean'],4),np.round(r['ci95'],4),np.round(r['loo'],4),r['down'],r['n_queries_down'])
print('exceptions',[n for n,v in out['ap_all']['attn_photo']['class_means'].items() if v>=0]);write('sides.json',out)
