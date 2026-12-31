from selall import *
from selindex import Index

@t.inference_mode()
def run(j):
 V,G=loadall(j);m=Index(G);h=t.Generator(device='cuda').manual_seed(42)
 A,B=t.randperm(len(G),generator=h,device='cuda').chunk(2);models=[Index(G[k]) for k in (A,B)]
 tmp=[];chosen=[]
 for b in V.split(128):
    x=b.cuda();f=x[:,0];pick,u=m.choose(x);v=x[t.arange(len(x)),pick];chosen.append(pick.cpu())
    (ia,a),(ib,c)=[z.choose(x,100) for z in models];agreement=(ia==ib).float()
    # Repeatability from independent photo halves, and a direct check against initial sketch.
    sim=t.nn.functional.cosine_similarity(a,c);cos=(v*f).sum(1);coh=u.norm(dim=1)
    score=(v@G.T);seed=((f-m.mu)@G.T).topk(200,dim=1).indices
    overlap=((score.gather(1,seed)>=score.topk(200,1).values[:,-1:]).float().mean(1))
    tmp.append(t.stack([agreement,sim,cos,coh,overlap],1).cpu())
 r=t.cat(tmp).numpy();idx=t.cat(chosen).numpy();z=np.load('pair47_'+j+'.npz');a=z['ap'].astype(float);f=a[:,0];d=a[np.arange(len(a)),idx]-f;y=z['y'];loss=d<=-10;out={}
 for name,val in zip(['same_patch','same_direction','near_fp','cohesion','overlap'],r.T):
    ranked=np.searchsorted(np.sort(val[~loss]),val[loss],side='left')+np.searchsorted(np.sort(val[~loss]),val[loss],side='right')
    auc=1-ranked.mean()/2/sum(~loss);reject=val==0 if name=='same_patch' else val<np.quantile(val,.25)
    out[name]=[float(auc),reject.mean(),loss[reject].mean(),loss[~reject].mean(),d[reject].mean(),d[~reject].mean(),ci(d*(~reject),y),int((loss&~reject).sum())]
 save('selrisk',j,out)
init()
for j in '12':run(j)
print('DONE')
