"""Direct recalculation of every eligible query, then peak-matched sensitivity."""
from .role_tailmass_report import np,d,rows,data,summary
from .role_tailrank_report import mean

def report():
    for k,key in [('W','B'),('N','N')]:
        y,ok,deep,_,X=rows(k);_,eligible,q,ids,n,a=data(key,True);c=ids[y];ix=np.arange(len(y))
        w=np.load(d/f'role_{key.lower()}writepredict.npz');G=[];L=[];A=[];C=[]
        for b,seed in enumerate((43,44)):
            g=np.random.default_rng(seed).permutation(n)%16;G.append(g);sizes=np.bincount(g)
            T=w[k+str(seed)];L.append(T);U=a[k+str(seed)];A.append(U)
            for j in np.flatnonzero(ok):
                t=g[c[j]];ctrl=[i for i in range(16) if i!=t and sizes[i]==sizes[t]]
                h=U[j];u=h[1+t];v=h[17+t];f=h[0];m=sum(h[1+i] for i in ctrl)/len(ctrl);p=sum(h[17+i] for i in ctrl)/len(ctrl)
                assert max(abs(X[b,:,j]-[m-u,p-v,m-u-p+v,v-u,p-m,v-f,p-f]))<1e-12
        print(k,'checked rows',2*ok.sum())
        shared=np.bincount(G[0]*16+G[1],minlength=256).reshape(16,16)
        for i,j in [(0,1),(1,0)]:
            h=G[i][c];peak=L[i][ix,h];hit=(L[j]==peak[:,None]).all(2);s=hit.argmax(1)
            choose=deep&(hit.sum(1)==1)&(s!=G[j][c])&(np.bincount(G[i])[h]==np.bincount(G[j])[s])
            choose&=((shared if i==0 else shared.T)[h,s]>0)
            for u in (i,j):
                choose&=((L[u][:,:,0]==peak[:,0,None]).sum(1)==1)
                if k=='W':choose&=(L[u][:,:,0]>peak[:,0,None]).sum(1)>=2
            if k=='N':choose&=eligible&(G[j][q]!=s[:,None]).all(1)
            C.append(np.stack([np.where(choose,A[j][ix,s+t]-A[i][ix,h+t],np.nan) for t in (1,17)]))
        u,v=mean(np.array(C));summary(y,k+' fixed',u);summary(y,k+' renorm',v);summary(y,k+' diff',u-v)
if __name__=='__main__':report()
