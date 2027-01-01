from selcore import *
from selindex import Index
from gallery import paths
from torch.nn.functional import normalize

def loadce(j):
    for path,lg in [('ce_tokens'+j+'.npy','ce_cache'),('photo'+j+'.npy','gallery_fp')]:
        with open(path,'rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest() in Path(lg+'.log').read_text()
    return t.from_numpy(np.load('ce_tokens'+j+'.npy',mmap_mode='c')), Index(t.tensor(np.load('photo'+j+'.npy').T,device='cuda').contiguous())

def target(j):
    _,_,gl,_,y=paths('sketchy_'+j)
    return gl.cuda(),y.cuda()

def candidates(x):
    f=x[:,0];p=x[:,1:];ix=(p*f[:,None]).sum(2).argsort(dim=1,descending=True,stable=True)[:,:12]
    return f,p[t.arange(len(x),device=x.device)[:,None],ix]

@t.inference_mode()
def probe(j):
    V,m=loadce(j);L,Y=target(j);stats=[]
    for i in range(0,len(V),72):
        x=V[i:i+72].cuda();f,p=candidates(x);k,u=m.choose(x);r=x[t.arange(len(x)),k]
        seed=((f-m.mu)@m.G.T).topk(200,1).indices
        mirror=2*(r*f).sum(1,True)*f-r
        z=t.cat([r[:,None],mirror[:,None],p],1)@m.G.T
        ix=z.topk(200,2).indices;ex=(u@m.H.T).topk(200,1).indices
        hit=L[ix]==Y[i:i+len(x),None,None];base=(L[seed]==Y[i:i+len(x),None]).float().mean(1)
        qe=(L[ex]==Y[i:i+len(x),None]).float().mean(1);already=t.zeros_like(z[:,0]).scatter_(1,seed,1.)
        novel=1-already.gather(1,ix.flatten(1)).view_as(hit);new=(novel*hit).mean(2);allp=hit.float().mean(2)
        stats.append(t.stack([base,qe,allp[:,0],allp[:,1],allp[:,2:].amax(1),new[:,0],new[:,1],new[:,2:].amax(1)],1).cpu())
    a=t.cat(stats).numpy().astype(float);o={}
    for label,b in [('all',a),('hard',a[a[:,0]<.5]),('easy',a[a[:,0]>=.5])]:o[label]=[len(b),*(b.mean(0)*100).tolist()]
    save('ce_diag',j,o)
if __name__=='__main__':
    init()
    for j in '12':probe(j)
    print('DONE')
