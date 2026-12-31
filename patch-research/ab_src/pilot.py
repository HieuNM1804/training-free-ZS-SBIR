from probe import *

class Independent(Probe):
    def one(self,x):
        if x.shape!=(224,224,3) or x.dtype!=t.uint8:raise ValueError('one RGB input')
        return self.matrix(x[None])[0]
    def begin(self,img):
        v=self.v; z=v.conv1(((img.permute(0,3,1,2).float()/255-self.mu)/self.sd).contiguous()).flatten(2).transpose(1,2)
        return v.ln_pre(t.cat([v.class_embedding.expand(len(z),1,-1),z],1)+v.positional_embedding).transpose(0,1)
    def message(self,x):return unit((center(F.linear(x,self.W))*self.v.ln_post.weight)@self.v.proj)
    def read(self,x):
        z=self.L[11].ln_1(x[1:]).transpose(0,1)
        return (z@self.bank.T).transpose(1,2).softmax(-1),F.linear(z,self.wv)
    def pool(self,w,x):return (w.unsqueeze(2)@x.reshape(len(x),49,12,64).transpose(1,2)).reshape(len(x),768)

@t.inference_mode()
def experiment(cls,tag,split,limit=1536):
    v=load();p=cls(v);_,g,gl,q,ql=paths(split);h=hashlib.sha256();parts=[]; log('begin',tag,len(g),len(q))
    for i,b in enumerate(data.threaded_batches(Images(g),128,5,True)):
        h.update(memoryview(b.numpy()).cast('B'));parts.append(p.matrix(b.cuda(non_blocking=True)))
        if i%48==0:log('photo',i*128)
    a=t.cat(parts);assert a.shape==(len(g),len(p.names),512) and (a.norm(dim=-1)-1).abs().max()<1e-5
    assert h.hexdigest()==C['coverage'][split][2];log('index frozen',a.shape)
    try:p.one(t.empty(2,224,224,3,device='cuda',dtype=t.uint8));raise AssertionError('accepted two')
    except ValueError:pass
    rgb=t.zeros((224,224,3),device='cuda',dtype=t.uint8)
    stream=t.cuda.Stream();stream.wait_stream(t.cuda.current_stream())
    with t.cuda.stream(stream):
        for _ in range(4):p.one(rgb)
    t.cuda.current_stream().wait_stream(stream)
    if getattr(p,'capture',True):
        graph=t.cuda.CUDAGraph()
        with t.cuda.graph(graph):emb=p.one(rgb)
        def encode_one(row):rgb.copy_(row);graph.replay();return emb
    else:encode_one=p.one
    ids=np.sort(np.random.default_rng(42).choice(len(q),limit,replace=False)) if limit else np.arange(len(q))
    tests=[(0,0,'FP')]+[(i,j,s+'_'+p.names[k]) for k in range(1,len(p.names)) for i,j,s in [(0,k,'p'),(k,0,'q'),(k,k,'both')]]
    qi=t.tensor([u for u,_,_ in tests],device='cuda');pa=a.transpose(0,1)[[u for _,u,_ in tests]].contiguous();del parts,a
    out=[];n=0;rank=t.arange(1,len(g)+1,device='cuda');labels=gl.cuda();y=ql[ids].cuda();gcheck=hashlib.sha256()
    for raw in data.threaded_batches(Images([q[i] for i in ids]),32,4,True):
        buf=[];gcheck.update(memoryview(raw.numpy()).cast('B'))
        for row in raw.cuda(non_blocking=True):
            z=encode_one(row);buf.append(t.bmm(pa,z[qi,:,None]).squeeze(-1))
        values=t.stack(buf);target=y[n:n+len(buf)];n+=len(buf);idx=t.argsort(values,dim=2,descending=True,stable=True);rel=labels[idx].eq(target[:,None,None]).float();cnt=rel.cumsum(-1);ap=(rel*cnt/rank).cumsum(-1)
        out.append(t.stack([ap[:,:,-1]*100/cnt[:,:,-1],ap[:,:,199]*100/cnt[:,:,199].clamp_min(1),cnt[:,:,99],cnt[:,:,199]/2],2).cpu().numpy())
        if n%1024==0:log('q',n)
    scores=np.concatenate(out);assert n==len(ids) and np.isfinite(scores).all()
    np.savez_compressed(tag+'.npz',scores=scores,names=[k for i,j,k in tests],y=y.cpu().numpy(),ids=ids)
    log('DONE',len(g),n,gcheck.hexdigest(),t.cuda.max_memory_allocated(),scores.mean(0,dtype=float)[:,int(split[-1])-1].round(3))
