"""Standalone check from RGB without oracle files or other query features."""
from allpatch import AllPatches, paths, load, encode_gallery, query_stream, Images, log
from selindex import Index
from selcore import init, ci, t, np, hashlib, save
from tf_sbir import metrics
from importlib.metadata import version

@t.inference_mode()
def evaluate(model,j):
    split='sketchy_'+j
    classes,g,gl,q,y=paths(split)
    G=encode_gallery(model,g,split)[1].T.contiguous()
    index=Index(G)
    h=hashlib.sha256(); scores=[]; selections=[]; n=0
    for x,_ in query_stream(model,q,h):
        ids,u=index.choose(x)
        chosen=x[t.arange(len(x),device=x.device),ids]
        s=t.stack([x[:,0]@G.T,chosen@G.T,u@index.H.T],1)
        if n%1024==0:
            patch,row=index.retrieve_one(model,Images(q)[n].cuda())
            assert patch+1==ids[0].item() and (row-s[0,1]).abs().max()<1e-4
        scores.append(s.cpu());selections.append(ids.cpu());n+=len(x)
        if n%4096==0:log(j,'sketches',n)
    assert n==len(q)
    picked=t.cat(selections).numpy(); sim=t.cat(scores).flatten(0,1)
    labels=y.repeat_interleave(3)
    it=metrics.metric_batches(zip(sim,labels,strict=True),gl,0 if j=='1' else 200,100 if j=='1' else 200,3)
    rows=t.cat(list(it)).double().numpy().reshape(n,3,2)*100
    a,b,c=rows[:,:,0].T
    assert np.isfinite(rows).all()
    res=dict(n=n,photos=len(g),metric=rows.mean(0).tolist(),gain=ci(b-a,y.numpy()),vs_expand=ci(b-c,y.numpy()),rgb=h.hexdigest(),picked=hashlib.sha256(picked.tobytes()).hexdigest(),classes=classes,versions={pkg:version(pkg) for pkg in ['torch','torchmetrics','torchvision','numpy','Pillow']})
    log(j,res['metric']);save('selrgb',j,res)

if __name__=='__main__':
    init();model=AllPatches(load())
    for j in '12':evaluate(model,j)
    print('DONE')
