import os,cupy as cp
from .role_b1spectrum import inv,swap_order,t,io,nt,pv,np,metric

# One block per positive photo. Compare all negatives in the four official rankings.
kern=cp.RawKernel(r'''
extern "C" __global__ void cross4(const int* r,const float* val,const int* pos,const int* cls,const int* lab,int* out){
 int k=blockIdx.x,b=k/800,p=pos[k];if(p<0)return;
 int a=4*17100*b;int v[4]={0,0,0,0};
 for(int j=threadIdx.x;j<17100;j+=256){
  if(lab[j]==cls[b])continue;
  int bits=0;
  #pragma unroll
  for(int h=0;h<4;++h){int m=a+h*17100;bits|=(r[m+j]<r[m+p])<<h;}
  if(bits==6||bits==9){bool tie=false;
    #pragma unroll
    for(int h=0;h<4;++h){int m=a+h*17100;tie|=(val[m+j]==val[m+p]);}
    ++v[2*tie+(bits==9)];
  }
 }
 for(int h=0;h<4;++h){for(int s=16;s;s>>=1)v[h]+=__shfl_down_sync(0xffffffff,v[h],s);
 if(threadIdx.x%32==0)atomicAdd(out+4*k+h,v[h]);}
}''','cross4')

def tally(score,y,lab,idx):
    V=((score+1)*.5).clamp(t.finfo(score.dtype).eps,1.)
    order=V.topk(17100,2).indices.cuda();V=V.cuda();B=len(y)
    axis=t.arange(1,17101,dtype=t.int32,device='cuda')
    R=t.empty_like(order,dtype=t.int32).scatter_(2,order,axis.expand_as(order))
    cls=y.int().cuda();P=idx[cls.long()];valid=P>=0;length=valid.sum(1)
    z=t.zeros(B,800,4,dtype=t.int32,device='cuda')
    with cp.cuda.ExternalStream(t.cuda.current_stream().cuda_stream):
        kern((B*800,),(256,),tuple(cp.asarray(x) for x in (R,V,P,cls,lab,z)))
    w=valid[:,None,:]/R.gather(2,P.clamp_min(0).long()[:,None].expand(-1,4,-1)).double()/length[:,None,None]
    ap=(w.sort(2,descending=True).values*t.arange(1,801,device='cuda')).sum(2)
    weights=t.stack([w[:,1]+w[:,2],w[:,0]+w[:,3]],2).repeat(1,1,2)
    return t.cat([ap,(weights*z).sum(1),z.sum(1).double()],1).cpu().numpy()

@t.inference_mode()
def run(dev):
    io.setup();t.set_num_threads(2);ref,c=nt.cached();q,g=c['q'].cuda(),c['g'].cuda();Q,F=c['W'].cuda()
    model=pv.rebuild(*c['W']);A=model.output_atoms
    query=swap_order(inv.source(model,q).softmax(1),(100*(q@Q.T)).softmax(1).double())
    gallery=swap_order(g.double()@A.T,(100*(g@F.T)).softmax(1).double())
    _,lab,src=io.labels();y=lab[src];lab=lab.int().cuda();idx=t.full((25,800),-1,dtype=t.int32,device='cuda')
    for i in range(25):
        p=t.where(lab==i)[0];assert 0<len(p)<=800;idx[i,:len(p)]=p.int()
    rows=[]
    for l in (0,1):
        pairs=[]
        for i in [l,l+2]:
            p=query[i];raw=p@A;norm=raw.norm(dim=1,keepdim=True)
            for j in [2*dev,2*dev+1]:
                if j==0:
                    X=pv.query(model,q,601,30.) if i==0 else t.nn.functional.normalize(raw,dim=1).float()
                    Y=g
                else:X,Y=(p/norm if j==2 else p).float(),gallery[j].float()
                pairs.append((X,Y))
        chunks=[]
        for h in range(0,len(q),64):
            score=t.stack([(x[h:h+64]@v.T).cpu() for x,v in pairs],1).contiguous()
            chunks.append(tally(score,y[h:h+64],lab,idx))
            if h%4096==0:print(dev,l,h,flush=True)
        rows.append(np.concatenate(chunks));print(l,rows[-1].mean(0),flush=True)
    np.savez_compressed(io.OUT/('role_'+('bn'[dev])+'idxor.npz'),data=rows,code=io.sha(__file__),ck=io.visual.CHECKPOINT_SHA,dev=os.environ['CUDA_VISIBLE_DEVICES'],gpu=t.cuda.get_device_name(),cache=ref['cache'],ev=io.sha(metric.evaluate.__file__),body=io.sha(inv.__file__))
if __name__=='__main__':run(0)
