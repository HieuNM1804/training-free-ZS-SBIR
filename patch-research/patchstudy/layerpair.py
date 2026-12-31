from study import *
class Layers(Readouts):
    # The final readout uses the same projection in every case.
    keys=['11','10','9','8','10_11','9_10','8_9','9_11','10k11v','11k10v','state','all']
    def matrix0(self,x):
        for block in self.L[:8]:x=block(x)
        h=[x]
        for b in self.L[8:11]:h.append(b(h[-1]))
        z=t.stack([self.L[11].ln_1(s[1:].transpose(0,1)) for s in h]);q=z@self.bank.T
        def read(k,v):
            a=k.transpose(1,2).softmax(-1);return self.message(self.pool(a,F.linear(v,self.wv)))
        vals=[read(q[i],z[i]) for i in [3,2,1,0]]
        for i,j in [(2,3),(1,2),(0,1),(1,3)]:vals.append(read((q[i]+q[j])/2,(z[i]+z[j])/2))
        vals.extend([read(q[2],z[3]),read(q[3],z[2]),self.fp((h[2]+h[3])/2),read(q.mean(0),z.mean(0))])
        return t.stack(vals,dim=1)
    def photos(self,rgb):return self.matrix0(self.begin(rgb))
    def one(self,rgb):
        if rgb.shape!=(224,224,3) or rgb.dtype!=t.uint8:raise ValueError('single sketch')
        return self.matrix0(self.begin(rgb[None]))[0],self.bank[:1,0]
