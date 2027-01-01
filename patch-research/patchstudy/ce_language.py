from without_fp31 import *
from ce_bank import banks
from ce_readouts import encode
class Lang(Readouts):
    def one(self,rgb):
        if rgb.shape!=(224,224,3) or rgb.dtype!=t.uint8:raise ValueError('one sketch')
        fp,n,_,native=encode(self.v,((rgb[None].cuda().permute(0,3,1,2).contiguous().float()/255-self.mu)/self.sd))
        return n[0],fp[0]
@t.inference_mode()
def run():
    m=Lang(load());log(t.cuda.get_device_name());T,_=banks(t.jit.load(os.environ['FP_CLIP'],map_location='cpu').state_dict());np.save('t_ce.npy',T.cpu().numpy());log('T',hashlib.sha256(Path('t_ce.npy').read_bytes()).hexdigest())
    for j in '12':
        _,g,gl,q,y=paths('sketchy_'+j);out=[];a=[];v0=np.load('ce_tokens'+j+'.npy',mmap_mode='r');i=0
        for raw in data.threaded_batches(Images(g),96,5,True):
            a.append(encode(m.v,(raw.cuda().permute(0,3,1,2).contiguous().float()/255-m.mu)/m.sd)[2].cpu())
        h=hashlib.sha256()
        for z,w in query_stream(m,q,h):
            assert abs(w.cpu().numpy()-v0[i:i+len(z),0]).max()<1e-4
            out.append(z.cpu());i+=len(z)
        path=Path('p376_ce'+j+'.npz');np.savez(path,g=t.cat(a).numpy(),q=t.cat(out).numpy(),rgb=h.hexdigest());log(j,i,hashlib.sha256(path.read_bytes()).hexdigest(),h.hexdigest())
    log('DONE')
run()
