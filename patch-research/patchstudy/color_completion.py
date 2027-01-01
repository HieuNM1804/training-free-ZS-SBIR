"""Paired recovery of omitted color. One sketch, one photo and constant resources."""
from direct_core import init,post,t,np,save,verified,features,labels,interval
from color_completion_encode import Inside,Images,paths,data,encode,draw,coefficients,load,cv2,Path
from ranking_depth import measure,original
from direct_word_matches import pairs
from template_retention import report
import time


def combine(s,w):
    # [query, 6, photo], [photo, 6]
    return (s*w.T).sum(1)


def pixel_test(v,j,T,Q,P,w):
    _,g,_,sk,_=paths('sketchy_'+j)
    def actual(qi,gi):
        # Fresh data readers, geometry, image encodings, weights and scores.
        a=Inside([sk[i] for i in qi])
        raw,m=map(t.stack,zip(*(a[i] for i in range(len(qi)))))
        q=draw(v,raw.cuda(),m.cuda())[:,1:7]
        photos=Images([g[i] for i in gi])
        rgb=t.stack([photos[i] for i in range(len(gi))]).cuda()
        mu,sd=[t.tensor(z,device='cuda')[:,None,None] for z in (data.CLIP_MEAN,data.CLIP_STD)]
        x=rgb.permute(0,3,1,2).contiguous().float()/255
        p=post(encode(v,(x-mu)/sd)[2].double(),T)
        weights=coefficients(rgb)
        assert t.equal(w[gi],weights)
        s=(post(q.flatten(0,1).double(),T)@p.T).view(len(qi),6,-1)
        return combine(s,weights)
    iq=np.linspace(0,len(sk)-1,8,dtype=int).tolist()
    scores=combine((post(Q[iq,:6].flatten(0,1).double(),T)@P.T).reshape(len(iq),6,len(g)),w)
    ie=((np.linspace(0,len(g)-1,8,dtype=int)+7)%len(g)).tolist()
    top=scores.argmax(1).tolist()
    a=t.stack([actual([i],[k])[0,0] for i,k in zip(iq,ie)])
    b=actual(iq,ie)
    c=actual(iq[::-1]+iq[:2],top+ie[::-1]+top+ie)
    d=actual(iq,top+ie)
    e=actual(iq[::-1]+iq,ie)
    errors=[float(x.abs().max()) for x in (a-b.diag(),b-scores[:,ie],b-c[:8,8:16].flip([0,1]),
            d-scores[:,top+ie],b-e[8:],b-c[:8,24:].flip(0),b[:2]-c[8:,24:])]
    assert max(errors)<2e-4 and all(np.isfinite(errors))
    return dict(absolute=errors,strict_higher=int((scores.max(1).values>scores[:,ie].diag()).sum()),
                pairs=len(iq),tolerance=2e-4)


def paired(stat,y):
    # Eligibility and side preferences are measured only after ranking P376.
    z=t.cat(stat).numpy()
    valid=(z[:,:,0]==1)&(z[:,:,1]<=.01)
    assert np.all(z[:,:,1]>-1e-9)
    classes,ix=np.unique(y,return_inverse=True)
    w=np.random.default_rng(42).multinomial(len(classes),np.ones(len(classes))/len(classes),10000)
    w=np.vstack([np.ones(len(classes)),w])
    out={}
    def pool(values,mask):
        sums=np.bincount(ix,weights=(values*mask).sum(1))
        counts=np.bincount(ix,weights=mask.sum(1))
        den=w@counts
        return np.divide(w@sums,den,out=np.full_like(den,np.nan),where=den>0)
    def ci(a):
        if not np.isfinite(a[0]):return [None]*3
        if not np.all(np.isfinite(a)):return [float(a[0]),None,None]
        return [float(a[0]),*np.quantile(a[1:],[.025,.975]).tolist()]
    vals=[]
    for label,pos in [('right',2),('wrong',4)]:
        delta=z[:,:,pos]
        dist=z[:,:,pos+1]
        lo=valid&(dist<=5/12)
        hi=valid&~lo
        a,b=pool(delta,lo),pool(delta,hi)
        vals.append((a,b))
        out[label]=dict(n=[int(lo.sum()),int(hi.sum())],queries=[int(lo.any(1).sum()),int(hi.any(1).sum())],
                        low=ci(a),high=ci(b),change=ci(b-a))
    (a,b),(c,d)=vals
    out['interaction']=ci((b-a)-(d-c))
    delta=z[:,:,2]-z[:,:,4]
    win=z[:,:,6]==1
    out['difference']=ci(pool(delta,valid))
    vote=50+50*np.sign(delta)
    out['balanced']=ci((pool(vote,valid&win)+pool(vote,valid&~win))*.5)
    return out


def sample(s,uniform,test,pi,L,Y,w):
    ix=pairs(s[:,pi],L,Y)[:,0]
    row=t.arange(len(s),device=s.device)[:,None]
    i,k=pi[ix[:,:,0]],pi[ix[:,:,1]]
    gap=(s[row,i]/s[row,k]).log()
    hit=ix[:,:,2].bool()
    diff=(test/uniform).log()
    tv=.5*(w-1/6).abs().sum(1)
    vals=[ix[:,:,3],gap]
    for p in (t.where(hit,i,k),t.where(hit,k,i)):
        vals.extend([diff[row,p],tv[p]])
    return t.stack([*vals,ix[:,:,2]],2).cpu()


@t.inference_mode()
def run(j,v):
    log=Path('color_completion_encode.log')
    for _ in range(900):
        s=log.read_text()
        if 'color_completion_encode_'+j+'.json ' in s:break
        if 'Traceback' in s:raise RuntimeError(s[-400:])
        time.sleep(2)
    else:raise TimeoutError(j)
    F,H,Q,B,T,V,hashes=features(j)
    T=T.double()
    p=post(B.double(),T)
    path='color_completion'+j+'.npz'
    hashes[path]=verified((path,'color_completion_encode'))
    with np.load(path) as a:
        rendered=t.tensor(a['q'],device='cuda')
        w=t.tensor(a['w'],device='cuda')
    assert (w.sum(1)-1).abs().max()<1.e-13
    check=pixel_test(v,j,T,rendered,p,w)
    print(j,'pixels',check)
    names,L,Y,pi=labels(j)
    rows={}
    ranks=[]
    matches=[]
    for i in range(0,len(Q),256):
        sl=slice(i,i+256)
        s0=post(Q[sl].double(),T)@p.T
        all_s=(post(rendered[sl].flatten(0,1).double(),T)@p.T).reshape(len(s0),7,len(p))
        s=all_s[:,:6]
        test=combine(s,w)
        uniform=s.mean(1)
        scores=dict(fp=F[sl]@H.T,p376=s0,test=test,uniform=uniform,
                    complement=combine(s,w.roll(3,1)),cycle=combine(s,w[:,[2,0,1,5,3,4]]),
                    gray=all_s[:,6],**dict(zip('RGBCMY',s.unbind(1))))
        matches.append(sample(s0,uniform,test,pi,L,Y[sl],w))
        for key,val in scores.items():
            a,r=measure(val[:,pi],L,Y[sl],key=='test')
            rows.setdefault(key,[]).append(a)
            if r is not None:ranks.append(r)
    z=report(j,names,rows,L,Y,check,hashes)
    z['ties']=paired(matches,Y.cpu().numpy())
    print(j,{k:round(v[0],3) for k,v in z['metrics'].items()},z['ties']['interaction'])
    z['kd']=original(rows['test'],ranks,L,Y)
    print('official',j,z['kd'])
    save('color_completion',j,z)


if __name__=='__main__':
    init()
    cv2.setNumThreads(1)
    v=load()
    for j in '12':run(j,v)
    print('DONE')
