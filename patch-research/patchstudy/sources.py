from study import *
class Sources(Readouts):
    def one(self,rgb,verify=False):
        if rgb.shape!=(224,224,3) or rgb.dtype!=t.uint8:raise ValueError('one sketch')
        x=self.begin(rgb[None])
        for b in self.L[:10]: x=b(x)
        b=self.L[10];m=b.attn
        Q,K,V=F.linear(b.ln_1(x)[:,0],m.in_proj_weight,m.in_proj_bias).view(50,3,12,64).permute(1,2,0,3).unbind()
        s=(Q[:,1:]@K.transpose(1,2))/8; a=s.softmax(-1);message=a@V
        peak=(t.arange(50,device=x.device)==s.argmax(-1,keepdim=True))
        alt=s.masked_fill(peak,-t.inf).softmax(-1)@V
        # Exact unprojected change after discarding one source. Avoid division at a near-unit maximum.
        rest=(message[:,:,None]-a[...,None]*V[:,None])/(1-a[...,None]).masked_fill(peak[...,None],1.)
        delta=message[:,:,None]-t.where(peak[...,None],alt[:,:,None],rest)
        if verify:
            I=t.eye(50,dtype=t.bool,device=x.device)
            direct=s[:,None].masked_fill(I[None,:,None,:],-t.inf).softmax(-1)@V[:,None]
            err=(message[:,:,None]-direct.transpose(1,2)-delta).abs().max().item()
            assert err<2e-5,err
            log('Leave-one-source-out max abs error',err)
        mass=delta[:,:,1:].square().sum((0,3));null=a[:,:,1:].square().sum(0)
        att,_=self.read(b(x));return t.stack([mass,null]),att.mean(1)[0]
@t.inference_mode()
def main():
    m=Sources(load());log(t.cuda.get_device_name())
    for j in '12':
        _,_,_,q,y=paths('sketchy_'+j);h=hashlib.sha256();p=Path('profile49_'+j+'.npz');assert hashlib.sha256(p.read_bytes()).hexdigest() in Path('profile49.log').read_text();z=np.load(p)
        m.one(Images(q)[len(q)//2].cuda(),True);n=0;err=0.;dst=Path('sources_'+j+'.npy');f=np.lib.format.open_memmap(dst,'w+',np.float32,(len(q),2,49,49))
        for maps,att in query_stream(m,q,h):
            a=maps.cpu().numpy();assert np.isfinite(a).all();f[n:n+len(a)]=a
            err=max(err,float(abs(att.cpu().numpy()-z['x'][n:n+len(a),0]).max()));n+=len(a)
            if n%4096==0 or n==32:log(j,n)
        f.flush();del f
        assert err<1.e-4 and np.array_equal(z['y'],y) and h.hexdigest()==str(z['rgb']) and n==len(q)
        log(j,n,err,hashlib.sha256(dst.read_bytes()).hexdigest())
    log('DONE')
main()
