"""Probe a change of label only after the direct pair scores have been locked."""
from bilateral_bank import load_bank,t,np,time,save,paths,interval,earlier
from transfer_control import pair_control,sources
from direct_core import init,post,verified
from error_triad import tags


def pair(q,p,Q,B,T):
    # Inputs n,512 or n,49,512. Positive/negative flags not accessible here.
    f,x=q
    h,z=p
    r=t.arange(len(x),device=x.device)
    sim=(x@h[:,:,None]).squeeze(2)
    rev=(z@f[:,:,None]).squeeze(2)
    pi=sim.argmax(1)
    pj=rev.argmax(1)
    u,w=x[r,pi],z[r,pj]
    a,b,c,d=[post(v.double(),T) for v in (Q,B,u,w)]
    dot=lambda p,z:(p*z).sum(1)
    return dict(fp=dot(f,h),p376=dot(a,b),max_patch=sim.amax(1),max_photo=rev.amax(1),
          patch_Q=dot(c,a),patch_B=dot(c,b),photo_Q=dot(d,a),photo_B=dot(d,b),
          patch_photo=dot(c,d),share_Q=(c.argmax(1)==a.argmax(1)).double(),
          share_B=(c.argmax(1)==b.argmax(1)).double()),pi,pj


def score(q,g,Q,B,T,r,s):
    out=[]
    for i,j in zip(r.split(512),s.split(512)):
        scores,u,w=pair((q[0][i],q[1][i]),(g[0][j],g[1][j]),Q[i],B[j],T)
        out.append((t.stack(list(scores.values()),1),u,w))
    a,u,w=[t.cat(z) for z in zip(*out)]
    return dict(zip(scores,a.T)),u,w


def describe(z,num,sy,classes):
    return interval(np.bincount(sy,weights=z)/num,classes)


@t.inference_mode()
def run(j):
    start=time.monotonic()
    q,g,sha,_=load_bank(j)
    old=earlier(j,sha,'heldout_grade')
    ref=earlier(j,sha,'transfer_control')
    for fn in ['p376_ce'+j+'.npz','t_ce.npy']:
        sha[fn]=verified((fn,'ce_language'))
    z=np.load('p376_ce'+j+'.npz')
    Q,B=[t.tensor(z[k],device='cuda') for k in ('q','g')]
    T=t.tensor(np.load('t_ce.npy'),device='cuda',dtype=t.float64)
    names,files,gl,qs,y=paths('sketchy_'+j)
    gl=gl.numpy()
    src,loc,wrong,_=sources(files,qs,gl,y.numpy())
    ix=t.tensor(src,device=T.device)
    tmp=t.cat([q[0],g[0][ix]])[:,None]
    ids,gap,_,_=pair_control(tmp,loc,wrong,gl[src])
    r=t.where(gap<=.001)[0]
    assert len(r)==ref['diagnostic_only']['all']['matched']['queries']
    pos=ix[ids['same'][r]-len(qs)]
    neg=ix[ids['matched'][r]-len(qs)]
    a,ip,jp=score(q,g,Q,B,T,r,pos)
    b,ineg,jn=score(q,g,Q,B,T,r,neg)
    assert all(t.isfinite(z).all() for z in [*a.values(),*b.values()])
    # Ground truth starts here. Never use these features as a retrieval rule.
    row=loc[r.cpu().numpy()]
    ind,back,num=np.unique(row,return_inverse=True,return_counts=True)
    cls=gl[src[ind]]
    wins={k:describe((50+50*(a[k]-b[k]).sign()).cpu().numpy(),num,back,cls) for k in a}
    assert abs(wins['max_patch'][0]-old['diagnostic_only']['metrics']['max_patch']['win_pct'][0])<1.e-5
    print(j,'wins',[(k,round(v[0],2)) for k,v in wins.items()],flush=True)
    voc,sha['eval']=tags(names,T.device)
    tgl=t.tensor(gl,device=T.device)
    correct=voc[tgl[pos]]
    competing=voc[tgl[neg]]
    allowed=(correct>=0)&(competing>=0)
    axis=(T[correct]-T[competing])
    def yes(f):
        return ((f.double()*axis).sum(1)>0)
    masks=dict(fp_sketch=yes(q[0][r]),Q=yes(Q[r]),sketch_pos=yes(q[1][r,ip]),
               sketch_neg=yes(q[1][r,ineg]),fp_photo_pos=yes(g[0][pos]),fp_photo_neg=~yes(g[0][neg]),
               B_pos=yes(B[pos]),B_neg=~yes(B[neg]),photo_pos=yes(g[1][pos,jp]),photo_neg=~yes(g[1][neg,jn]))
    m=masks
    masks.update(switch=m['sketch_pos']&~m['sketch_neg'],inverted=~m['sketch_pos']&m['sketch_neg'],
        both_right=m['sketch_pos']&m['sketch_neg'],both_wrong=~m['sketch_pos']&~m['sketch_neg'])
    groups={}
    for name,filter_ in [('all',allowed),('Q_right',allowed&m['Q']),('Q_wrong',allowed&~m['Q'])]:
        idx,sy,counts=np.unique(row[filter_.cpu().numpy()],return_inverse=True,return_counts=True)
        c=gl[src[idx]]
        stats={k:describe(z[filter_].double().cpu().numpy()*100,counts,sy,c) for k,z in masks.items()}
        groups[name]=dict(queries=int(filter_.sum()),sources=len(idx),classes=len(np.unique(c)),metrics=stats)
        print(j,name,len(idx),[(k,round(v[0],2)) for k,v in stats.items()],flush=True)
    save('patch_naming',j,dict(inputs=sha,diagnostic_only=groups,seed=42,n=len(r),n_source=len(ind),unmapped=int((~allowed).sum()),
         win_pct=wins,bootstrap_by_class=10000,seconds=time.monotonic()-start,device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
