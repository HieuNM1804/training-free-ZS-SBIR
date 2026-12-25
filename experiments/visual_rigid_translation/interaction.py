from report import *

def analyze(meta,z,bs):
    stat=lambda v:bs.ci(bs.total(v))
    n=z['joint'].sum((1,2,3));q=z['pair_changes'];h=z['path_data'];src=h[:,7]
    def net(i):
        r=q[:,meta['pairs'].index([i,1])]
        return 100.*(r[:,0]-r[:,1])/n
    def T(v):return v[:,12]+v[:,11]-v[:,13]-v[:,14]
    metrics={k:stat(m*T(z[k].astype(float))) for k,m in [('ap_all',100.),('ap200',100.),('hits200',1.)]}
    metrics.update(accuracy=stat(net(12)+net(11)-net(13)-net(14)),margin=stat(T(h[:,5,:,0])))
    metrics['negative']=all(v['ci95'][1]<0 for k,v in metrics.items() if k in ('ap_all','accuracy','margin'))
    ratio=lambda v,w:bs.ci(bs.total(v),bs.total(w))
    acc={}
    for i,mode in enumerate(meta['modes']):
        acc[mode]=dict(E=ratio(100*h[:,0,i,1],h[:,0,i,0]),source=stat(100*src[:,i,2]),deltaFP=stat(100*(src[:,i,2]-src[:,1,2])),margin=stat(h[:,5,i,0]),otherAP=stat(100*src[:,i,5]))
    write('interaction.json',dict(factorial=metrics,observations=acc,share=ratio(100*h[:,3,0,0],h[:,0,0,0]),margin_E=ratio(T(h[:,0,:,3]),h[:,0,0,0])))
