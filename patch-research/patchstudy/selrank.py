from selsupport import *
@t.inference_mode()
def run(j):
 v,G=inputs(j);mu=G.mean(0);H=t.nn.functional.normalize(G-mu,dim=1);idx=[];ixs=[]
 for b in v.split(96):
    seed=((b[:,0]-mu)@G.T).topk(200,1).indices;u=H[seed].mean(1);s=u@H.T
    tset=s.topk(200,1).indices;hit=t.zeros_like(s);hit.scatter_(1,tset,1.)
    p=b[:,1:]@G.T;ref=p.gather(2,tset[:,None].expand(-1,12,-1))
    z=(ref.mean(2)-p.mean(2))/p.std(2)
    rr=p.argsort(dim=2,descending=True);rank=rr.argsort(dim=2);order=rank.gather(2,tset[:,None].expand(-1,12,-1)).sort(2).values+1
    prec=t.arange(1,201,device='cuda')[None,None,:]/order.float();pap=prec.mean(2)
    w=-order.float().log().mean(2);srel=(p-u[:,None,:]@G.T).abs().mean(2)
    # How strongly do candidates retrieve the support when each candidate has equal relevance prior?
    P=t.stack([z,pap,w,-order.float().mean(2),ref.mean(2)-p.mean(2),prec[:,:,99],(order<=200).float().sum(2)],2)
    idx.append(P.argmax(1).cpu()+1);ixs.append(z.argmax(1).cpu()+1)
 ix=t.cat(idx).numpy();a,p,y,gl=labels(j);q=np.arange(len(y));out={}
 for k,r in zip(['base','ap','log','auc','margin','median','recall'],ix.T):
    d=report(r,a,p,y);d['vs_z']=ci(a[q,r]-a[q,ix[:,0]],y);out[k]=d
 save('selrank',j,out)
init()
for j in '12':run(j)
print('DONE')
