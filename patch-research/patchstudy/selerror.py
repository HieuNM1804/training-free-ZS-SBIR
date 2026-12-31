from selsupport import *

@t.inference_mode()
def run(j):
 v,G=inputs(j);seq=[];anchors=[];best=[]
 for b in v.split(128):
    s=b@G.T;z=(s-s.mean(-1,True))/s.std(-1,keepdim=True).clamp_min(1e-7)
    ids=s[:,0].topk(800,dim=1).indices;anchors.append(ids.cpu());u=z[:,1:].gather(2,ids[:,None].expand(-1,12,-1))
    seq.append(t.stack([u[:,:,:200].mean(2),u[:,:,:50].mean(2),u[:,:,50:200].mean(2),u[:,:,200:].mean(2),u[:,:,:800].mean(2)],1).argmax(2).cpu()+1)
    best.append(s[:,1:].topk(200,dim=2).indices.cpu())
 choices=t.cat(seq).numpy();ids=t.cat(anchors).numpy();tops=t.cat(best).numpy();a,p,y,gl=labels(j)
 hit=gl[ids]==y[:,None];q=np.arange(len(y));purity=hit[:,:200].mean(1);z5=choices[:,0]
 out={'purity':[hit[:,:50].mean(),hit[:,50:200].mean(),hit[:,200:].mean()]}
 for name,k in zip(['main','early','mid','deep','wide'],choices.T):out[name]=report(k,a,p,y)
 for n,m in [('empty',purity==0),('few',(purity>0)&(purity<.5)),('many',(purity>=.5)&(purity<1)),('perfect',purity==1)]:
    out[n]=[int(sum(m)),*[w[m].mean() for w in [a[:,0],a[q,z5],a[:,1:].max(1),a[q,choices[:,1]],a[q,choices[:,3]]]]]
 old=ids[:,:200];new=tops[q,z5-1];v=np.zeros((len(q),len(G)),bool);v[q[:,None],old]=True
 added=~v[q[:,None],new];real=gl[new]==y[:,None];out['added']=[added.sum()/len(y),(real&added).sum()/len(y),real.mean()]
 save('selerror',j,out)
init()
for j in '12':run(j)
print('DONE')
