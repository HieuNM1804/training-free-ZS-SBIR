from study import *
@t.inference_mode()
def measure():
    for j in '12':
        _,g,gl,q,y=paths('sketchy_'+j); h=hashlib.sha256(); rows=[]
        for rgb in data.threaded_batches(Images(q),96,6,True):
            h.update(memoryview(rgb.numpy()).cast('B'))
            ink=1.-rgb.float().mean(3)/255.; x=t.linspace(-1,1,224);total=ink.sum((1,2)).clamp_min(1.e-6)
            radius=t.maximum(x[:,None].abs(),x[None,:].abs());border=(radius>159.5/223);touch=(radius>.97)
            cx=(ink*x).sum((1,2))/total;cy=(ink*x[:,None]).sum((1,2))/total
            area=ink.reshape(-1,7,32,7,32).mean((2,4));sig=area>.001
            rows.append(t.stack([(ink*border).sum((1,2))/total,(cx*cx+cy*cy).sqrt(),total/224**2,(ink*touch).sum((1,2))/total,sig.sum((1,2)).float()],1))
        f=Path('geometry_'+j+'.npz');a=t.cat(rows).numpy();reference=np.load('check_'+j+'.npz');assert h.hexdigest()==str(reference['rgb']) and np.array_equal(y.numpy(),reference['y']) and np.isfinite(a).all()
        np.savez_compressed(f,ap=a,y=y.numpy(),names=['border','offset','mass','edge','active'],rgb=h.hexdigest())
        log(j,len(a),np.quantile(a,[.1,.5,.9],axis=0),hashlib.sha256(f.read_bytes()).hexdigest())
    log('DONE')
measure()
