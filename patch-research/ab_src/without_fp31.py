"""Sketchy full-gallery patch ablation. No gallery feedback in selection."""
from pathlib import Path
import sys,os,csv
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/'CF-strokes/S001/src'))
os.environ.setdefault('FP_ROOT','D:/Sketchy')
from pilot import *

class Readouts(Independent):
    def stem(self,rgb):
        x=self.begin(rgb)
        for block in self.L[:11]: x=block(x)
        return x

    def native(self,x):
        return unit(self.v.ln_post(self.L[11](x).transpose(0,1))@self.v.proj)

    def photos(self,rgb):
        x=self.stem(rgb)
        return t.stack([self.native(x)[:,0],self.fp(x)],1)

    def one(self,rgb):
        if rgb.shape!=(224,224,3) or rgb.dtype!=t.uint8:raise ValueError('one RGB sketch only')
        x=self.stem(rgb[None]);b=self.L[11]
        full=self.native(x)[0]
        # Reproduce the original last attention row, including the CLS self key.
        q,k,_=F.linear(b.ln_1(x)[:,0],b.attn.in_proj_weight,b.attn.in_proj_bias).view(50,3,12,64).permute(1,2,0,3).unbind()
        att=((q[:,:1]@k.transpose(-1,-2))/8).softmax(-1).mean(0)[0,1:]
        a,h=self.read(x);fp=self.message(self.pool(a,h));patch=self.message(h)[0]
        vec=t.cat([full[:1],fp,full[1:],patch])
        return vec,t.stack([att.argmax(),a.mean(1)[0].argmax()])


def reference(split):
    src=root/'records/replica80_ap.npz'
    assert hashlib.sha256(src.read_bytes()).hexdigest()==json.loads((root/'replica80.audit.json').read_text(encoding='utf-8-sig'))['sha256']
    ref=np.load(src,allow_pickle=False);j=split[-1]
    return ref[j+'y'],{k:v for k,v in zip(ref[j+'names'],ref[j+'ap'].T)}


def encode_gallery(model,g,split):
    h=hashlib.sha256();out=[];n=0
    for x in data.threaded_batches(Images(g),96,6,True):
        h.update(memoryview(x.numpy()).cast('B'));out.append(model.photos(x.cuda(non_blocking=True)));n+=len(x)
        if n%3072==0:log(split,'photos',n)
    log(split,'gallery',n,h.hexdigest())
    assert h.hexdigest()==C['coverage'][split][2]
    return t.cat(out).permute(1,2,0).contiguous()

def evaluate(rows,G,split,query_labels,gl):
    # All 49 full rankings per representation. Only the evaluator sees a label.
    cut=200 if split.endswith('2') else 0
    rank=t.arange(1,(cut or G.shape[2])+1,device='cuda')
    L=gl.cuda();Y=query_labels.cuda(); n=0;stats=[];kd=[]
    for vectors,indices in rows:
        # Each sketch is encoded alone. Scores are grouped only in evaluation.
        fixed=[];aps=[]
        for z,ix in zip(vectors.unbind(),indices.unbind()):
            s=z@G
            scores=((s+1)*0.5).clamp(min=t.finfo(s.dtype).eps,max=1.)
            order=scores.topk(cut,dim=2).indices if cut else scores.argsort(dim=2,descending=True,stable=True)
            hits=L[order].eq(Y[n]).float();cum=hits.cumsum(2)
            ap=(hits*cum/rank).sum(2)*100/cum[:,:,-1].clamp_min(1)
            blocks=[ap[:,:2]];sel=[s[0,0],s[1,1]]
            for offset,i in zip([2,51],ix.unbind()):
                j=offset+i.reshape(1);patches=ap[:,offset:offset+49]
                blocks.append(t.cat([ap.index_select(1,j),patches.amax(1,True),patches.mean(1,True)],1))
                sel.extend(s.index_select(1,j)[:,0].unbind())
            aps.append(t.cat(blocks,dim=1));fixed.append(t.stack(sel));n+=1
        fix=t.stack(fixed).cpu();stats.append(t.stack(aps).cpu())
        pairs=zip(fix.flatten(0,1),query_labels[n-len(fix):n].repeat_interleave(6),strict=True)
        kd.append(t.cat(list(metrics.metric_batches(pairs,gl,cut,200 if cut else 100,2)))[:,0].reshape(len(fix),6)*100)
        if n%1024==0 or n==len(Y) or n==32:log(split,'queries',n,'of',len(Y))
    return t.cat(stats).double().numpy(),t.cat(kd).double().numpy()


def query_stream(model,q,digest):
    rgb=t.zeros((224,224,3),device='cuda',dtype=t.uint8)
    try:model.one(t.stack([rgb,rgb]));raise AssertionError('accepted batch')
    except ValueError:pass
    stream=t.cuda.Stream();stream.wait_stream(t.cuda.current_stream())
    with t.cuda.stream(stream):
        for _ in range(5):model.one(rgb)
    t.cuda.current_stream().wait_stream(stream);graph=t.cuda.CUDAGraph()
    with t.cuda.graph(graph):z,i=model.one(rgb)
    for raw in data.threaded_batches(Images(q),32,5,True):
        digest.update(memoryview(raw.numpy()).cast('B'));a=[];b=[]
        for item in raw.cuda(non_blocking=True):
            rgb.copy_(item);graph.replay();a.append(z.clone());b.append(i.clone())
        yield t.stack(a),t.stack(b)

@t.inference_mode()
def run():
    m=Readouts(load());log('device',t.cuda.get_device_name());
    for split in ['sketchy_1','sketchy_2']:
        _,g,gl,q,y=paths(split);labels,ref=reference(split)
        assert np.array_equal(y.numpy(),labels);log('validated',split,len(g),len(q))
        G=encode_gallery(m,g,split);digest=hashlib.sha256()
        a,k=evaluate(query_stream(m,q,digest),G,split,y,gl)
        for v in (a,k):assert len(v)==len(y) and np.isfinite(v).all()
        mae=np.abs(a[:,[0,1,0,1,0,1],[0,1,2,2,5,5]]-k).mean(0)
        diffs=np.mean(abs(k[:,:2]-np.stack([ref['CLIP'],ref['FP']],1)),axis=0)
        log('KD error',mae,'replica',diffs,'sha',digest.hexdigest())
        log('scores GPU',a.mean(0),'KD',k.mean(0))
        np.savez_compressed(root/('without_fp31_'+split[-1]+'.npz'),ap=a,kd=k,labels=labels,mae=mae,base_err=diffs,rgb=digest.hexdigest())
        assert max(mae)<.01 and max(diffs)<.01
    log('FINISHED')
if __name__=='__main__':run()
