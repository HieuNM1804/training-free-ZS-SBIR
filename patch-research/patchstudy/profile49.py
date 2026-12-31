from study import *
class Profile(Readouts):
    names=['FP']+[f'p{i}' for i in range(49)]
    def one(self,rgb):
        if rgb.shape!=(224,224,3) or rgb.dtype!=t.uint8:raise ValueError('one RGB sketch')
        x=self.stem(rgb[None]);att,v=self.read(x);f=self.message(self.pool(att,v));v=v[0];a=att[0];p=self.message(v)
        before=(center(F.linear(v,self.W))*self.v.ln_post.weight)@self.v.proj
        ink=(255-rgb.float()).mean(2).reshape(7,32,7,32).mean((1,3)).flatten()/255
        ranks=a.argsort(dim=1,descending=True,stable=True).argsort(1)
        return t.cat([f,p]),t.stack([a.mean(0),ink,(p*f).sum(1),before.norm(dim=1),(ranks<5).sum(0),(ranks==0).sum(0),x[1:,0].norm(dim=1)])
@t.inference_mode()
def main():
    m=Profile(load());log('DEVICE',t.cuda.get_device_name())
    for j in '12':
        _,g,gl,q,y=paths('sketchy_'+j);ref=np.load('../ab_'+j+'.npz');file=Path('photo'+j+'.npy');assert hashlib.sha256(file.read_bytes()).hexdigest() in Path('gallery_fp.log').read_text()
        G=t.from_numpy(np.load(file)).cuda();assert G.shape==(512,len(g)) and np.array_equal(y.numpy(),ref['labels'])
        h=hashlib.sha256();rows=[];extras=[];n=0;Y=y.cuda();L=gl.cuda();cut=len(g) if j=='1' else 200;rank=t.arange(1,cut+1,device='cuda')
        for vec,info in query_stream(m,q,h):
            scores=((vec@G+1)*.5).clamp(min=t.finfo(t.float32).eps,max=1.)
            ix=scores.argsort(dim=-1,descending=True,stable=True) if j=='1' else scores.topk(200,dim=-1).indices
            hit=L[ix].eq(Y[n:n+len(info),None,None]).float();cum=hit.cumsum(2)
            ap=(hit*cum/rank).sum(2)*100/cum[:,:,-1].clamp_min(1)
            rows.append(ap.cpu());extras.append(info.cpu());n+=len(info)
            if n%2048==0 or n==32:log(j,n)

        v=t.cat(rows).numpy();s=t.cat(extras).numpy();mx=v[:,1:].max(1);fp=v[:,0];first=v[np.arange(n),s[:,0].argmax(1)+1]
        err=np.abs(np.stack([fp,first,mx],1)-np.stack([ref['kd'][:,1],ref['kd'][:,5],ref['ap'][:,1,6]],1)).mean(0)
        oracle=np.maximum(fp,mx).mean(dtype=float);log(j,'AP',fp.mean(),mx.mean(),oracle,'errors',err)
        assert n==len(q) and np.isfinite(v).all() and np.isfinite(s).all() and err.max()<.01 and h.hexdigest()==str(ref['rgb']) and abs(oracle-{'1':83.27021,'2':86.00027}[j])<.01,err
        file=Path('profile49_'+j+'.npz');np.savez_compressed(file,ap=v,x=s,y=y.numpy(),rgb=h.hexdigest(),err=err)
        log('saved',file,hashlib.sha256(file.read_bytes()).hexdigest())
    log('DONE')
main()
