"""Label-assisted audit only. Choose a word on one photo half and remove it on the other."""
from oracle_text_scores import Path,time,json,t,np,load_inputs,post,checksum,measure,init,save
from oracle_text_report import bootstrap,pixels
from patch_text_factor import replay
from gallery import paths
from ce_bank import IDBITS,IDSHA
import base64,hashlib

KEYS=['q','patch','q_drop','patch_drop','q_adjacent','patch_adjacent',
      'q_first','patch_first','q_name','patch_name','single','single_first']


def tags(j,y):
    # Exact one-token class identities are used solely in the evaluation ablation.
    f=Path(__file__).with_name('label_ids_eval.json')
    ids=np.flatnonzero(np.unpackbits(np.frombuffer(base64.b64decode(IDBITS),np.uint8))).astype('<i4')
    assert hashlib.sha256(ids.tobytes()).hexdigest()==IDSHA
    lookup={int(a):i for i,a in enumerate(ids)}
    codes=json.loads(f.read_text())
    names=paths('sketchy_'+j)[0]
    return np.array([lookup.get(codes[n],-1) for n in names])[y],checksum(f)


def one(j,A,B,ia,ib,x,q,p,T,gl,y,names):
    n=len(y)
    iv=A[:,1,1:50,0].argmax(1)+1
    patch=x[np.arange(n),iv]
    pa=p[ia]
    pb=p[ib]
    LA=t.tensor(gl[ia],device=x.device)
    LB=t.tensor(gl[ib],device=x.device)
    Y=t.tensor(y,device=x.device)
    tag=t.tensor(names,device=x.device)
    out=[]
    meta=[]
    explicit=0.
    checks=[[],[]]
    for i in range(0,n,128):
        sl=slice(i,i+128)
        z=post(q[sl],T)
        w=post(patch[sl],T)
        ids=w.argsort(dim=1,descending=True,stable=True)[:,:32].contiguous()
        values=w.gather(1,ids)
        support=pa.T.index_select(0,ids.flatten()).view(len(z),32,-1)
        dropped=w@pa.T
        table=dropped[:,None]-values[:,:,None]*support
        vs,order=measure(j,table.flatten(0,1),LA,Y[sl].repeat_interleave(32))
        # Earliest patch rank breaks ties. Adjacent control exchanges ranks 1/2, 3/4, etc.
        k=vs[:,0].view(-1,32).argmin(1)
        r=t.arange(len(z),device=x.device)
        win=ids[r,k]
        near=ids[r,k.bitwise_xor(1)]
        first=ids[:,0]
        correct=tag[sl]
        rq=(z>z[r,win][:,None]).sum(1)+1
        meta.append(t.stack([k+1,rq,win==correct,first==correct,
                             (ids==correct[:,None]).any(1),correct>=0],1))
        if not i%2048:
            o=order[:32]
            rank=t.empty_like(o,dtype=t.float32)
            rank.scatter_(1,o,t.arange(1,len(ia)+1,device=x.device,dtype=t.float32).expand_as(o))
            checks[0].append(((1-rank/(len(ia)+1)).cpu(),Y[i:i+1].repeat(32).cpu(),vs[:32,:2].cpu()))
            wc=w[:1].repeat(32,1)
            wc[t.arange(32,device=x.device),ids[0]]=0.
            explicit=max(explicit,float(abs(wc@pa.T-table[0]).max()))
        # Construct all B scores from scratch by setting the corresponding weight to zero.
        s=[z@pb.T,w@pb.T]
        for index in (win,near,first,correct):
            valid=index>=0
            for v in (z,w):
                u=v.clone()
                u[r[valid],index[valid]]=0.
                s.append(u@pb.T)
        s.extend([pb.T.index_select(0,win),pb.T.index_select(0,first)])
        b,order=measure(j,t.stack(s,1).flatten(0,1),LB,Y[sl].repeat_interleave(len(s)))
        out.append(b.view(len(z),len(s),5))
        if not i%2048:
            o=order[:len(s)*4]
            rank=t.empty_like(o,dtype=t.float32)
            rank.scatter_(1,o,t.arange(1,len(ib)+1,device=x.device,dtype=t.float32).expand_as(o))
            checks[1].append(((1-rank/(len(ib)+1)).cpu(),Y[i:i+4].repeat_interleave(len(s)).cpu(),b[:len(o),:2].cpu()))
    M=t.cat(out).cpu().numpy()
    R=t.cat(meta).cpu().numpy()
    e=max(abs(M[:,0]-B[:,1,50]).max(),abs(M[:,1]-B[np.arange(n),1,iv]).max())
    assert e<.001 and explicit<1.e-10
    return M,R,dict(endpoint=float(e),explicit=explicit,kd=[replay(c,l,j) for c,l in zip(checks,[LA,LB])])


def report(m,fields,y,mask):
    cl=y[mask]
    ci=bootstrap(cl)
    a={k:v for k,v in zip(KEYS,m[mask].transpose(1,0,2))}
    def gain(s):
        return a['patch'+s][:,0]-a['q'+s][:,0]
    base=gain('')
    lost=base-gain('_drop')
    return dict(n=len(cl),classes=len(np.unique(cl)),metrics={k:v.mean(0).tolist() for k,v in a.items()},
        gain={k or 'original':ci(gain(k)) for k in ('','_drop','_adjacent','_first','_name')},
        lost=ci(lost),over_half=ci(lost-.5*base),lost_vs_neighbor=ci(gain('_adjacent')-gain('_drop')),
        removed_from_patch=ci(a['patch'][:,0]-a['patch_drop'][:,0]),
        removed_from_q=ci(a['q'][:,0]-a['q_drop'][:,0]),
        pct={k:ci(v[mask]*100) for k,v in fields.items()})


def run(j):
    start=time.monotonic()
    x,h,q,b,T,pi,files,gl,y,sha,prev=load_inputs(j)
    path=Path('oracle_text_rows_'+j+'.npz')
    src=Path('oracle_text_report_'+j+'.json')
    assert checksum(src) in Path('oracle_text_report.log').read_text()
    old=json.loads(src.read_text())
    assert old['cache_sha']==checksum(path) and sha==old['inputs']
    z=np.load(path)
    assert np.array_equal(z['y'],y)
    stats=z['stats']
    name,sha['mapping_eval']=tags(j,y)
    p=post(b,T)
    folds=[z['A'],z['B']]
    runs=[]
    for i,idx in enumerate(folds):
        a=one(j,stats[:,1+i],stats[:,2-i],idx,folds[1-i],x,q,p,T,gl,y,name)
        runs.append(a)
        print(j,i,np.round(a[0][:,:,0].mean(0),3),a[-1],flush=True)
    m=(runs[0][0]+runs[1][0])*.5
    r=t.tensor(np.stack([v[1] for v in runs])).numpy()
    fields={k:v.mean(0) for k,v in dict(patch_first=r[:,:,0]==1,
       patch_2_to_32=r[:,:,0]>=2,in_q_head=r[:,:,1]<=32,
       in_q_middle=(r[:,:,1]>32)&(r[:,:,1]<=512),after_512=r[:,:,1]>512,
       exact_name=r[:,:,2],first_is_name=r[:,:,3],name_in_patch_top32=r[:,:,4]).items()}
    fp=stats[:,0,0,0,0]<50
    base=stats[:,0,1,50,0]<50
    groups={k:report(m,fields,y,mask) for k,mask in [('all',y>=0),('both_under50',fp&base),
         ('fp_only_under50',fp&~base),('p376_only_under50',~fp&base),('both_at_least50',~fp&~base),
         ('mapped',name>=0),('unmapped',name<0),('hard_mapped',fp&base&(name>=0))]}
    for key,u in groups.items():
        if key in old['report']['held_out']:
            target=old['report']['held_out'][key]['metrics']
            for k,prior in [('q','p376'),('patch','text_best')]:
                assert abs(np.subtract(target[prior],u['metrics'][k])).max()<.001
        print(j,key,'gain',np.round([v[0] for v in u['gain'].values()],3),
              'vs half',np.round(u['over_half'],3),flush=True)
    ck=pixels(j,x,h,q,b,T)
    save('patch_word_removal',j,dict(inputs=sha,prior=checksum(src),cache=old['cache_sha'],
          diagnostic_only=groups,checks=[v[-1] for v in runs],pixel=ck,seed=42,bootstrap_by_class=10000,
          workers=8,device=t.cuda.get_device_name(),seconds=time.monotonic()-start,
          peak=t.cuda.max_memory_allocated(),columns=old['columns']))


if __name__=='__main__':
    init()
    with t.inference_mode():
        for j in '12':run(j)
    print('DONE')
