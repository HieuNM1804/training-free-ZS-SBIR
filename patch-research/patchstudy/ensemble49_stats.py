def ensemble_summary():
    from pathlib import Path
    import hashlib, numpy as np, json
    root=Path('/content/fp80_b32/patchstudy')
    log=(root/'ensemble49.log').read_text()
    if 'DONE ensemble49' not in log:
        print(log[-1600:]);return
    rows=[]
    for j in '12':
        file=root/('ensemble49_'+j+'.npz');sha=hashlib.sha256(file.read_bytes()).hexdigest()
        assert sha in log
        z=np.load(file);ref=np.load(root/('profile49_'+j+'.npz'))
        assert np.array_equal(z['y'],ref['y']) and str(z['rgb'])==str(ref['rgb'])
        ap=z['ap'].astype(float);names=z['names'].tolist();pr=z['pr'].mean(0,dtype=float)
        i=np.argsort(-ref['x'][:,0],axis=1,kind='stable')[:,:5];a=np.take_along_axis(ref['ap'][:,1:],i,axis=1)
        assert np.abs(ap[:,1]-a[:,0]).mean()<.01
        fp=ap[:,0];assert abs(fp.mean()-[69.159,64.6915][int(j)-1])<.01
        cls,idx=np.unique(z['y'],return_inverse=True);k=len(cls);idx=idx.reshape(-1)
        w=np.random.default_rng(42).multinomial(k,np.ones(k)/k,10000)
        d=ap-fp[:,None];s=np.zeros((k,len(names)));np.add.at(s,idx,d)
        lo,hi=np.quantile((w@s)/(w@np.bincount(idx))[:,None],[.025,.975],axis=0)
        for h,name in enumerate(names):
            v=d[:,h];rows.append([j,len(v),k,name,ap[:,h].mean(),pr[h],v.mean(),lo[h],hi[h],(v>=10).mean()*100,(v<=-10).mean()*100,v.clip(min=0).mean(),v.clip(max=0).mean(),sha])
        print('VALID',j,len(fp),k,'MAE',z['errors'],'att5 alone',a.mean(dtype=float),'oracle top3 random',np.sort(ref['ap'][:,1:],axis=1)[:,-3:].mean(dtype=float))
    print('DATA49',json.dumps(rows,allow_nan=False))
ensemble_summary()
