from study import *
class Alternatives(Readouts):
    def photos(self,rgb):
        x=self.begin(rgb)
        for b in self.L[:10]: x=b(x)
        b=self.L[10];r=x+b.attention(b.ln_1(x));d=b.mlp(b.ln_2(r));y=r+d
        a,v=self.read(y);e,u=self.read(x);f=self.message(self.pool(a,v));pre=self.message(self.pool(e,u));val=self.message(self.pool(a,u))
        def mix(g):
            w=(e.log()+(a.log()-e.log())*g).softmax(2)
            value=u.reshape(len(x[0]),49,12,64)+(v-u).reshape(len(x[0]),49,12,64)*g.transpose(1,2).unsqueeze(-1)
            return self.message(self.pool(w,value.reshape_as(u)))
        delta=(1-(unit(u.reshape(len(u),49,12,64))*unit(v.reshape(len(v),49,12,64))).sum(-1)).mean(2)[:,None]
        glob=mix(1-t.sigmoid(2*(delta-delta.mean(2,True))/delta.std(2,keepdim=True).clamp_min(1.e-6)))
        result=t.stack([f,pre,mix(t.full_like(delta,.5)),glob,self.fp(x+d),val],1)
        return result
@t.inference_mode()
def main():
    model=Alternatives(load())
    for j in '12':
        sp='sketchy_'+j;_,g,gl,q,y=paths(sp);G=encode_gallery(model,g,sp).cpu().numpy()
        assert abs(G[0]-np.load('photo'+j+'.npy')).max()<1.e-5
        dest=Path('depth'+j+'.npy');np.save(dest,G);log(dest,hashlib.sha256(dest.read_bytes()).hexdigest())
    log('DONE')
if __name__=='__main__': main()
