from .head_pairs import io,freeze,torch,np
@torch.inference_mode()
def run():
 io.setup();Q=freeze.source('sketch')[0]['visual'].cuda();P=freeze.source('photo')[0]['visual'].cuda()
 b=np.load(io.OUT/'word_collision.npz');y,L,G=[b[k] for k in ('y','gl','gt')];n=len(L);j=np.load(io.OUT/'cross_distractor.npz')['j']
 hit=np.zeros((25,n),bool);hit[y,j]=1;ties=np.zeros_like(hit)
 for l in range(0,len(y),64):
    s=((Q[l:l+64]@P.T).cpu().numpy()+1)*.5;s=s.clip(np.finfo('f').eps,1)
    for k,t in enumerate(s,l):ties[y[k]]|=(t==t[j[k]])&(L!=y[k])
 assert np.all(~hit|ties)
 F=np.stack([hit.any(0),ties.any(0)]);rows=[]
 key=np.unique(601*L+G,return_inverse=True)[1];size=np.bincount(key)
 C=np.array([(np.bincount(key,f)/size)[key] for f in F])
 for l in range(0,len(y),64):
    s=(Q[l:l+64]@P.T).cpu();S=((s+1)*.5).clamp(torch.finfo(s.dtype).eps,1.)
    I=S.topk(n,1).indices.numpy()
    for k,t in enumerate(I,l):
        pos=L[t]==y[k];p=t[pos];r=np.flatnonzero(pos)+1;prec=np.arange(1,len(r)+1)/r
        z=[prec.mean()];assert t[~pos][0]==j[k]
        for f,c in zip(F,C):
            a=f[p];g=key[p];o=np.argsort(g,kind='stable');w=g[o];h=a[o]
            rank=np.arange(len(w))-np.searchsorted(w,w)
            left=np.bincount(w,h,minlength=len(size));right=np.bincount(w,~h,minlength=len(size))
            pairs=(left*right).sum();wins=(size[w[h]]-1-rank[h]).sum()-(left*(left-1)).sum()/2
            if k%1024==0:
                eq=g[:,None]==g[None];v=eq&a[:,None]&~a[None];assert v.sum()==pairs and np.triu(v).sum()==wins
            z.extend([a.mean(),wins,pairs]);
            for flag in (a,c[p]):z.extend([(flag*prec).mean(),flag[:100].mean(),flag[r<=100].sum()/len(r)])
        rows.append(z)
 print(F.sum(1),np.mean(rows,0))
 np.savez_compressed(io.OUT/'distractor_trade.npz',x=rows,flags=F,code=io.sha(__file__),base=io.sha(io.OUT/'cross_distractor.npz'),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
