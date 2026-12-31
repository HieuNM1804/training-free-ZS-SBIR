from without_fp31 import *
import hashlib
class AllPatches(Readouts):
    def one(self,rgb):
        if rgb.shape!=(224,224,3) or rgb.dtype!=t.uint8:raise ValueError('one sketch')
        x=self.stem(rgb[None]);z=self.L[11].ln_1(x[1:,0]);v=F.linear(z,self.wv)
        a=(self.bank@z.T).softmax(-1)[None];p=self.message(v);f=self.message(self.pool(a,v[None]))
        return t.cat([f,p]),(p*f).sum(1)
@t.inference_mode()
def main():
 m=AllPatches(load());log('device',t.cuda.get_device_name())
 for j in '12':
    _,g,gl,q,y=paths('sketchy_'+j);h=hashlib.sha256();z=np.load('pair47_'+j+'.npz');n=0
    file=Path('allpatch'+j+'.npy');assert not file.exists()
    d=np.lib.format.open_memmap(file,mode='w+',dtype='float32',shape=(len(q),50,512));err=0
    for v,c in query_stream(m,q,h):
        end=n+len(v);d[n:end]=v.cpu().numpy();err=max(err,float(abs(c.cpu().numpy()-z['cos'][n:end]).max()));n=end
        if n%4096==0:log(j,n,err)
    d.flush();del d;assert h.hexdigest()==str(z['rgb']) and n==len(q) and err<1e-6
    with file.open('rb') as f:log('cached',j,n,err,hashlib.file_digest(f,'sha256').hexdigest())
 log('DONE')
if __name__=='__main__':main()
