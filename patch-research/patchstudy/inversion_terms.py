"""Post-ranking decomposition. The CUDA code cannot update the retrieval scores."""
from error_triad import tags
from direct_core import t,np,interval
import cupy as cp

FIELDS=['target','competitor','other','target_center','target_fp_name','target_fp',
        'other_q','other_p','other_both','other_fp','other_both_fp','fp']
KEYS=[g+'_'+a for g in ('111','011') for a in FIELDS]+['unmapped','tie','photo','white']
PRIMARY=[0,1,2,12,13,14,24,25,26,27]
CODE=r"""
extern "C" __global__ void audit(const long long* loc, const int* order, const int* y,
    const int* label, const int* ids, const double* q, const double* p, const double* centered,
    const double* fpname, const double* qt, const double* pt, const float* fpr,
    const int n, const int k, const int c, const int gallery, int* counts) {
    // One warp for every ranked positive. Ignore all subsequent photos.
    int h=(blockDim.x*blockIdx.x+threadIdx.x)/32;
    if(h>=n) return;
    int i=loc[2*h], j=loc[2*h+1], lane=threadIdx.x%32;
    int pos=order[i*k+j], u=y[i], a=pos*c;
    int cnt[27]={0};
    double qy=q[i*c+u], ay=p[a+u];
    for(int r=lane;r<j;r+=32) {
        int neg=order[i*k+r], w=label[neg], b=neg*c;
        if(w==u) continue;
        if(ids[u]<0 || ids[w]<0){cnt[24]++;continue;}
        double qc=q[i*c+w], ac=p[a+w], by=p[b+u], bc=p[b+w];
        if(qy==qc || ay==ac || by==bc){cnt[25]++;continue;}
        if(ay<ac || bc<by){cnt[26]++;continue;}
        int g=(qy>qc)?0:12;
        bool fp=fpr[i*gallery+pos]>fpr[i*gallery+neg];
        cnt[g+11]+=fp;
        if(ay<=by) {
            cnt[g]++;
            cnt[g+3]+=centered[a+u]>centered[b+u];
            cnt[g+4]+=fpname[a+u]>fpname[b+u];
            cnt[g+5]+=fp;
        } else if (qy*(ay-by)+qc*(ac-bc)<=0.) {
            cnt[g+1]++;
        } else {
            cnt[g+2]++;
            bool sq=qy>=qt[i],sp=ay>=pt[pos];
            cnt[g+6]+=sq;
            cnt[g+7]+=sp;
            cnt[g+8]+=sq && sp;
            cnt[g+9]+=fp;
            cnt[g+10]+=sq && sp && fp;
        }
    }
    #pragma unroll
    for(int a0=0;a0<27;++a0) {
        int v=cnt[a0];
        #pragma unroll
        for(int d=16;d>0;d/=2) v+=__shfl_down_sync(0xffffffff,v,d);
        if(lane==0) counts[h*27+a0]=v;
    }
}
"""
kernel=cp.RawKernel(CODE,'audit',options=('--fmad=false',))


def literal(order,y,L,ids,q,p,c,f,qt,pt,r):
    tag=L[order]
    rank=t.where(tag==y)[0]
    out=t.zeros(len(KEYS),device=q.device,dtype=t.double)
    if len(rank)==0:
        out[-1]=100
        return out
    for j in rank.split(32):
        a0,b0=t.where((tag[None]!=y)&(t.arange(len(tag),device=q.device)[None]<j[:,None]))
        if not len(a0):continue
        pos,neg=order[j[a0]],order[b0]
        w=L[neg]
        wt=100/((j[a0].double()+1)*len(rank))
        qy,qc=q[y],q[w]
        ay,ac=p[pos,y],p[pos,w]
        by,bc=p[neg,y],p[neg,w]
        unseen=(ids[y]<0)|(ids[w]<0)
        tie=~unseen&((qy==qc)|(ay==ac)|(by==bc))
        photo=~(tie|unseen)&((ay<ac)|(bc<by))
        valid=~(unseen|tie|photo)
        right=r[pos]>r[neg]
        yn=ay<=by
        rn=(qy*(ay-by)+qc*(ac-bc))<=0
        assert (rn|~(valid&yn)).all()
        bad=yn
        mixed=~yn&rn
        good=~yn&~rn
        sq=qy>=qt
        sp=ay>=pt[pos]
        fields=[bad,mixed,good,bad&(c[pos,y]>c[neg,y]),bad&(f[pos,y]>f[neg,y]),bad&right,
                good&sq,good&sp,good&sq&sp,good&right,good&sq&sp&right,right]
        for k,mask in enumerate([qy>qc,qy<qc]):
            for idx,term in enumerate(fields):
                out[12*k+idx]+=wt[valid&mask&term].sum()
        for idx,term in enumerate([unseen,tie,photo]):
            out[24+idx]+=wt[term].sum()
    return out


def allocate(order,y,L,ids,q,p,c,f,qt,pt,r,verify=False):
    n,k=order.shape
    pos=L[order]==y[:,None]
    hs=pos.sum(1)
    loc=t.nonzero(pos).contiguous()
    out=t.zeros(n,len(KEYS),device=q.device,dtype=t.double)
    if len(loc):
        inputs=[loc,order.int(),y.int(),L.int(),ids.int(),q,p,c,f,qt,pt,r]
        assert all(x.is_contiguous() for x in inputs)
        count=t.empty(len(loc),27,device=q.device,dtype=t.int32)
        with cp.cuda.ExternalStream(t.cuda.current_stream().cuda_stream):
            kernel(((len(loc)+3)//4,),(128,),tuple(cp.from_dlpack(x.detach()) for x in inputs)
                   +tuple(np.int32(z) for z in (len(loc),k,len(ids),len(L)))+(cp.from_dlpack(count),))
        i,j=loc.T
        expected=j+1-pos.cumsum(1)[i,j]
        assert t.equal(count[:,PRIMARY[:-1]].sum(1),expected)
        out[:,:-1].index_add_(0,i,count.double()*(100/((j.double()+1)*hs[i]))[:,None])
    out[hs==0,-1]=100
    err=0.
    if verify:
        hard=int((pos.cumsum(1)*~pos).sum(1).argmin())
        for j in (0,hard,n-1):
            z=literal(order[j],y[j],L,ids,q[j],p,c,f,qt[j],pt,r[j])
            err=max(err,float((out[j]-z).abs().max()))
        assert err<1e-7,err
    return out.cpu(),err


def summarize(z,y):
    h={k:x for k,x in zip(KEYS,z.T)}
    for group in ['111','011']:
        def field(s):return h[group+'_'+s]
        total=field('target')+field('competitor')+field('other')
        h[group]=total
        h[group+'_target_minus_rest']=2*field('target')-total
        h[group+'_other_minus_rest']=2*field('other')-total
        h[group+'_other_q_only']=field('other_q')-field('other_both')
        h[group+'_other_p_only']=field('other_p')-field('other_both')
        h[group+'_other_neither']=field('other')-field('other_q')-field('other_p')+field('other_both')
    return {k:interval(a,y) for k,a in h.items()}
