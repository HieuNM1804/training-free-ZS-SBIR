"""Same-position receiver replay with clean or blank external CLS and patch keys/values."""
from allpatch import AllPatches,load,paths,query_stream,Images
from cr_ballot import wait_for,file_hash
from selcore import *
from torch.nn import functional as F

def kv(block,x):
    a=block.attn
    z=F.linear(block.ln_1(x),a.in_proj_weight[768:],a.in_proj_bias[768:])
    return z.reshape(50,2,12,64).permute(1,2,0,3)

class Paths(AllPatches):
    def __init__(self,vision):
        super().__init__(vision)
        self.white=t.full((224,224,3),255,device="cuda",dtype=t.uint8)
        self.fixed=[]
        self.diag=t.eye(50,device="cuda",dtype=t.bool)[1:][None,None]
        x=self.begin(self.white[None])
        for layer in self.L[:11]:
            self.fixed.append(kv(layer,x).contiguous())
            x=layer(x)
        self.blank=self.project(x[1:,0])

    def project(self,z):
        return self.message(F.linear(self.L[11].ln_1(z),self.wv))

    def one(self,rgb):
        if rgb.shape!=(224,224,3) or rgb.dtype!=t.uint8:raise ValueError("one RGB sketch")
        source=self.begin(rgb[None])
        z=source[1:,0].expand(4,-1,-1).contiguous()
        for b,base in zip(self.L[:11],self.fixed):
            ext=kv(b,source)
            source=b(source)
            # B neither, C class only, P nonself peers only, F all senders.
            c=t.cat((ext[:,:,:1],base[:,:,1:]),2)
            p=t.cat((base[:,:,:1],ext[:,:,1:]),2)
            k,v=t.stack((base,c,p,ext),1).unbind(0)
            h=F.linear(b.ln_1(z),b.attn.in_proj_weight,b.attn.in_proj_bias)
            q,own_k,own_v=h.view(4,49,3,12,64).permute(2,0,3,1,4).unbind()
            logits=t.where(self.diag,(q*own_k).sum(-1,keepdim=True),q@k.mT)
            weight=(logits/8).softmax(-1)
            self_w=weight[:,:,:,1:].diagonal(dim1=-2,dim2=-1).unsqueeze(-1)
            m=weight.masked_fill(self.diag,0.)@v+self_w*own_v
            z=z+b.attn.out_proj(m.transpose(1,2).reshape(4,49,768))
            z=z+b.mlp(b.ln_2(z))
        return self.project(z),self.project(source[1:,0])

@t.inference_mode()
def direct(model,rgb,i,case):
    # Standard full MHA with a physically substituted receiver, independent of vectorized attention.
    x=model.begin(rgb[None])
    w=model.begin(model.white[None])
    state=x[i+1:i+2]
    for b in model.L[:11]:
        u=(x if case&2 else w).clone()
        u[:1]=x[:1] if case&1 else w[:1]
        u[i+1:i+2]=state
        state=b(u)[i+1:i+2]
        x,w=b(x),b(w)
    return model.project(state[0,0])

def fixture(m,files):
    errors=[]
    for ix in [0,len(files)//2,len(files)-1]:
        rgb=Images(files)[ix].cuda()
        vectors,ref=m.one(rgb)
        for patch in (0,24,48):
            for case in range(4):
                z=direct(m,rgb,patch,case)
                errors.append((z-vectors[case,patch]).abs().max())
    err=float(t.stack(errors).max())
    print("direct replay",len(errors),err,flush=True)
    assert err<.0001
    return len(errors),err

def run(m,j):
    old=wait_for("cr_propose",j)
    enc=wait_for("ink_encode",j)
    assert file_hash(f"ce_tokens{j}.npy")==old["tokens"]
    assert file_hash(f"ink_mass{j}.npy")==enc["mass"]
    _,_,_,files,_=paths("sketchy_"+j)
    ref=np.load(f"ce_tokens{j}.npy",mmap_mode="r")
    ink=np.load(f"ink_mass{j}.npy")
    n=len(files)
    assert n==len(ref)==len(ink)==enc["n"]
    count,trial=fixture(m,files)
    filename=Path(f"ip_vectors{j}.npy")
    assert not filename.exists()
    data=np.lib.format.open_memmap(filename,mode="w+",dtype="float32",shape=(n,3,49,512))
    offset=0
    h=hashlib.sha256()
    errors=t.zeros(4,device="cuda")
    for all_,source in query_stream(m,files,h):
        sl=slice(offset,offset+len(all_))
        white=t.tensor(ink[sl]==0,device="cuda")
        m0=t.tensor(ref[sl,1:],device="cuda")
        err=t.stack(((source-m0).abs().max(),(all_[:,3]-m0).abs().max(),
                     ((all_[:,0]-m.blank).abs()*white[:,:,None]).max(),
                     (all_.norm(dim=-1)-1).abs().max()))
        errors=t.maximum(errors,err)
        if offset==0:
            print("initial",j,err.tolist(),flush=True)
            assert errors.max()<.0001
        data[sl]=all_[:,:3].cpu().numpy()
        offset+=len(all_)
        if offset%1536==0:print("encoded",j,offset,n,flush=True)
    assert offset==n and h.hexdigest()==enc["rgb"] and errors.max()<.0001
    data.flush()
    save("ink_paths",j,dict(conditions=["B","C","P"],n=n,rgb=h.hexdigest(),
          tokens=old["tokens"],mass=enc["mass"],sha=file_hash(filename),
          checks=["reference","F","white_B","unit"],errors=errors.tolist(),
          direct_n=count,direct_max=trial,white=int((ink==0).sum())))

if __name__=="__main__":
    init()
    with t.inference_mode():
        model=Paths(load())
        for j in "12":run(model,j)
    print("DONE")
