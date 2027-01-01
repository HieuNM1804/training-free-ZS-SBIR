from without_fp31 import *
class Native(Readouts):
    def one(self,rgb):
        if rgb.shape!=(224,224,3) or rgb.dtype!=t.uint8:raise ValueError('one sketch')
        x=self.stem(rgb[None]);v=self.native(x)[0];return v[0],self.fp(x)[0]
@t.inference_mode()
def run():
    m=Native(load());log(t.cuda.get_device_name())
    for j in '12':
        split='sketchy_'+j;_,g,gl,q,y=paths(split);both=encode_gallery(m,g,split).transpose(1,2)
        assert abs(both[1]-t.from_numpy(np.load('photo'+j+'.npy').T).cuda()).max()<1e-4
        h=hashlib.sha256();out=[];cache=np.load('ce_tokens'+j+'.npy',mmap_mode='r');n=0
        for z,w in query_stream(m,q,h):
            assert abs(w.cpu().numpy()-cache[n:n+len(z),0]).max()<1e-4
            out.append(z.cpu());n+=len(z)
        path=Path('native_ce'+j+'.npz');np.savez(path,g=both[0].cpu().numpy(),q=t.cat(out).numpy(),rgb=h.hexdigest());log(j,n,hashlib.sha256(path.read_bytes()).hexdigest(),h.hexdigest())
    log('DONE')
run()
