"""Check every receiver by recomputing with native MHA and actual masks."""
from smoke import t,tarfile,without,routes

@t.inference_mode()
def test_edges():
    t.manual_seed(9);t.set_num_threads(2)
    with tarfile.open('ket-qua/anh-anh/P198/visual.tgz')as z:
        m={};exec(z.extractfile('image/experiments/one_sketch/visual.py').read(),m)
    net=m['VisionTransformer'](224,32,768,12,12,512).eval()
    b,c=net.transformer.resblocks[9:11];x=t.randn(50,1,768);raw=b(x)
    l=b.ln_1(x);cond=without(b,x.transpose(0,1));out=routes(c,raw.transpose(0,1),cond)
    y=c.ln_1(raw);buf=[None];errors=[]
    for i in range(1,50):
        mask=t.zeros(50,50,dtype=t.bool);mask[:,i]=True
        u=x+b.attn(l,l,l,attn_mask=mask,need_weights=False)[0]
        buf.append(c.ln_1(u+b.mlp(b.ln_2(u))))
    for i in range(1,50):
        k=buf[i].clone();k[i]=y[i];diag=y.clone();diag[i]=buf[i][i]
        null=y.clone()
        for j in range(50):
            if j==i:continue
            nxt=i%49+1
            if nxt==j:nxt=nxt%49+1
            assert nxt!=i and nxt!=j
            null[j]=buf[nxt][j]
        for idx,(key,value)in enumerate([(y,y),(k,y),(y,k),(k,k),(null,y),(diag,y)]):
            h=raw[i]+c.attn(y[i:i+1],key,value,need_weights=False)[0][0]
            ref=h+c.mlp(c.ln_2(h));u=out[idx][:,i]
            errors.append(float((ref-u).abs().max()));t.testing.assert_close(ref,u,atol=4.e-6,rtol=2.e-5)
    print('native rows',len(errors),'max abs error',max(errors))
if __name__=='__main__':test_edges()
