from selcore import *
@t.inference_mode()
def run(j):
 v,G=inputs(j);a,_,y,gl=labels(j);A=t.from_numpy(gl).cuda();Y=t.from_numpy(y).cuda();n=len(y)
 xx=[];C=t.nn.functional.normalize(t.nn.functional.one_hot(A).float().T@G,dim=1);m=G.mean(0)
 for i in range(0,n,192):
    p=v[i:i+192,:3];ss=p@G.T;s=ss[:,1:];f=ss[:,:1];b=len(p);mask=(A[None]==Y[i:i+b,None])[:,None]
    u=s.mean(-1);sd=s.std(-1);z=(s-u[:,:,None])/sd[:,:,None];top=s.topk(100,dim=2)
    pos=(s*mask).sum(2)/mask.sum(2);neg=(s*~mask).sum(2)/(~mask).sum(2)
    # Examine which photos the two patch directions promote on a common FP shortlist.
    ix=f.topk(200,dim=2).indices.expand(-1,2,-1);support=s.gather(2,ix).mean(2)
    cent=G[top.indices].mean(2);vote=(cent-m).norm(dim=2)
    rows=[pos,-neg,pos-neg,(pos-u)/sd,u,sd,top.values.mean(2),(top.values.mean(2)-u)/sd,(z**3).mean(2),vote,support-u,(support-u)/sd,((p[:,1:]@C.T).amax(2)-u)/sd]
    xx.append(t.stack(rows,dim=2).cpu().numpy())
 x=np.concatenate(xx);diff=x[:,0]-x[:,1];d=a[:,1]-a[:,2];out={}
 for name,l in zip('label_pos label_neg label_margin label_zpos mean sd top100 ztop100 skew compact fp200 zfp200 label_bestclass'.split(),diff.T):
    r=np.sign(l)*np.sign(d);out[name]=[np.mean(.5+.5*r[mask]) for mask in (d!=0,abs(d)>=10)]+[float(np.mean(l*np.sign(d)))]
 save('selprobe',j,out)
init()
for j in '12':run(j)
print('DONE')
