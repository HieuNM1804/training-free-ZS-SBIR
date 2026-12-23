from .role_bidloss import t,nt,io,np,os

@t.inference_mode()
def run(k):
    io.setup();t.set_num_threads(2);ref,c=nt.cached();old=io.OUT/'role_nidloss.npz';l=np.load(old);L={};out={}
    a,b=[t.from_numpy(l[h]).cuda() for h in ('a','b')]
    g=t.from_numpy(ref['g']).cuda().long();s=ref['s'];y=g[s]
    if k=='B':L=t.load(io.META/'idloss22.pt',mmap=True,weights_only=True)
    else:
        q,G=[t.cat([(100*(b.cuda()@T.T)).softmax(1) for b in c[u].split(512)]) for u,T in zip('qg',c[k].cuda())]
        rows=[];a0=t.arange(1,len(g)+1,device='cuda').double()
        for i in range(0,len(y),64):
            o=(((q[i:i+64]@G.T).cpu()+1)*.5).topk(len(g),1).indices.cuda();hit=g[o]==y[i:i+64,None]
            w=hit/(hit.sum(1,True)*a0);neg=(~hit)*w.flip(1).cumsum(1).flip(1);pos=w*(~hit).cumsum(1)
            z=((pos+neg)/pos.sum(1,True)).sqrt().float();rows.append(t.empty_like(z).scatter_(1,o,z))
        L[k]=t.cat(rows);del q,G,rows
    for key,R in L.items():
        X=R.cuda();parts=[]
        for i in range(0,len(s),256):
            h=X[i:i+256].double().square();r=t.zeros(len(h),25,device='cuda',dtype=t.double)
            r.scatter_add_(1,g.expand_as(h),h);r.scatter_(1,y[i:i+len(h),None],0.);parts.append(r.sqrt())
        M=t.cat(parts);res=[]
        for i,j in zip(a.split(256),b.split(256)):
            x=(X[i].double()-X[j].double()).square()/2;p=(x*(g==y[i,None])).sum(1)
            z=(M[i]-M[j]).square().sum(1)/2
            res.append(t.stack([p,x.sum(1)-p,z],1))
        out[key]=t.cat(res).cpu().numpy();print(key,out[key].mean(0),flush=True)
    np.savez_compressed(io.OUT/('role_'+k.lower()+'idnorm.npz'),ref=io.sha(old),code=io.sha(__file__),ck=io.visual.CHECKPOINT_SHA,dev=os.environ['CUDA_VISIBLE_DEVICES'],gpu=t.cuda.get_device_name(),**out)
if __name__=='__main__':run('B')
