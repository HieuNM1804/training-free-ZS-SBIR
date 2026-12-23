"""CPU-only tests on artificial vectors. No retrieval benchmark data."""
from .role_bposttwo import t, np, normalize, partition, metric, source, pv

@t.inference_mode()
def run():
    t.set_num_threads(1);t.manual_seed(42)
    def unit(n,k=512):return normalize(t.randn(n,k),dim=1)
    gallery=unit(137);gallery[11]=gallery[0];q=unit(7)
    y=t.arange(7)%4;g=t.arange(len(gallery))%4;g[11]=g[0]
    for B,n in [(True,601),(False,32875)]:
        if B:
            m=pv.rebuild(unit(601),unit(601),device='cpu')
            L=source(m,q);F=pv.query(m,q,601,30.);G=gallery
        else:
            L=100*(q@unit(n).T);F=L.softmax(1);G=(100*(gallery@unit(n).T)).softmax(1)
        def read(x):
            v=x/x.sum(1,True)
            return normalize(v@m.output_atoms,dim=1).float() if B else v
        a=L.softmax(1);idx=L.topk(2,1).indices
        order=t.from_numpy(np.random.default_rng(42).permutation(n)).long()
        H,D,Z=partition(a,idx,order);h=H.sum(1,True);d=D.sum(1,True)
        assert t.equal(H+D,a) and t.equal(a.sort(1).values,Z.sort(1).values)
        check=abs(read(H/h*h+D/d*d)-F).max().item();assert check<2e-5
        for f in [F,read(H),read(D),read(Z)]:
            scores=f@G.T
            res=metric.evaluate.batched_metrics(scores,y,g,0,100)
            ref=t.as_tensor(metric.metrics.evaluate_batch(list(zip(scores,y,strict=True)),g,0,100))
            assert res.shape==ref.shape==(7,2) and (ref-res).abs().max()<1e-6
        print('PASS',n,'reconstruction',check,'AP and P@100 4x7')

if __name__=='__main__':run()
