from selall import *
from selindex import Index
from tf_sbir import metrics

@t.inference_mode()
def run(j):
    V,G=loadall(j);n=len(V);q=np.arange(n);res={}
    _,_,Y,gl=labels(j);rng=np.random.default_rng(42);perm=rng.permutation(len(G));a,b=np.array_split(perm,2)
    base=np.arange(len(G));pk=100 if j=='1' else 200
    for key,src,dest,k in [('full',base,base,200),('AtoB',a,np.sort(b),100),('BtoA',b,np.sort(a),100)]:
        M=Index(G[src]);L=t.tensor(gl[dest],device='cuda');y=t.tensor(Y,device='cuda');vals=[];err=[];picks=[]
        for i in range(0,n,128):
            x=V[i:i+128].cuda();pick,u=M.choose(x,k);picks.append(pick.cpu())
            sel=x[t.arange(len(x),device='cuda'),pick]
            score=t.stack([x[:,0]@G[dest].T,sel@G[dest].T,u@t.nn.functional.normalize(G[dest]-M.mu,dim=1).T],1)
            ranks=((score+1)*.5).clamp(t.finfo(t.float32).eps,1.).argsort(dim=2,descending=True,stable=True)[:,:,:len(dest) if j=='1' else 200]
            hit=L[ranks].eq(y[i:i+len(x),None,None]).float();cum=hit.cumsum(-1)
            ap=(hit*cum/t.arange(1,hit.shape[2]+1,device='cuda')).sum(2)*100/cum[:,:,-1].clamp_min(1)
            row=t.stack([ap,cum[:,:,pk-1]*(100/pk)],2).cpu();vals.append(row)
            if i%1024==0:
                check=metrics.evaluate_batch(list(zip(score[0].cpu(),t.tensor([Y[i]]*3))),L.cpu(),0 if j=='1' else 200,pk)*100
                err.append(float(abs(row[0]-check).max()))
                assert M.choose(x[:1],k)[0].item()==pick[0].item()
        data=t.cat(vals).numpy().astype(float);ids=t.cat(picks).numpy();f,sel,ex=data[:,:,0].T;d=sel-f
        assert max(err)<.05 and np.isfinite(data).all()
        if key=='full':
            old=np.load('pair47_'+j+'.npz');dif=abs(old['ap'][q,ids]-sel)
            print(j,'match',dif.mean(),dif.max(),flush=True);assert dif.mean()<.002
        else:assert not np.intersect1d(src,dest).size
        res[key]=dict(n=len(f),index=len(src),gallery=len(dest),metrics=data.mean(0).tolist(),gain=ci(d,Y),vs_expand=ci(sel-ex,Y),loss10=int(sum(d<=-10)),gain10=int(sum(d>=10)),kd=max(err),selected=hashlib.sha256(ids.tobytes()).hexdigest(),class_delta=(np.bincount(Y,weights=d)/np.bincount(Y)).tolist())
        print(j,key,res[key]['gain'],flush=True)
    save('selcheck',j,res)
if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
