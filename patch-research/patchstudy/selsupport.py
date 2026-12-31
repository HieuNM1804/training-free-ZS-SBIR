from selcore import *

def select(v,G):
    s=v@G.T
    z=(s-s.mean(-1,True))/s.std(-1,keepdim=True).clamp_min(1e-7)
    ids=s[:,0].topk(200,dim=-1).indices[:,None].expand(-1,s.shape[1],-1)
    base=z.gather(2,ids).mean(2);raw=s.gather(2,ids).mean(2)
    return t.stack([base[:,1:6].argmax(1)+1,base[:,:6].argmax(1),raw[:,1:6].argmax(1)+1,base[:,1:].argmax(1)+1,base.argmax(1)],1)

def report(ix,a,p,y):
    q=np.arange(len(ix));d=a[q,ix]-a[:,0];r=a[q,ix]-a[:,1];val=a[q,ix]
    return dict(ap=val.mean(),pr=p[q,ix].mean(),vs_fp=ci(d,y),vs_near=ci(r,y),move=(ix!=0).mean(),gain10=int(sum(d>=10)),loss10=int(sum(d<=-10)),win=int(sum(d>0)),lose=int(sum(d<0)),oracle=np.maximum(val,a[:,0]).mean())
@t.inference_mode()
def run(j):
    v,G=inputs(j);rows=t.cat([select(batch,G) for batch in v.split(128)]).cpu().numpy()
    assert np.array_equal(select(v[3:4],G).cpu().numpy()[0],rows[3])
    a,p,y,_=labels(j);out={k:report(ix,a,p,y) for k,ix in zip(['z5','z5g','raw5','z12','z12g'],rows.T)}
    save('selsupport',j,out)
if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
