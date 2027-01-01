"""Small exact CPU checks for set membership, cut ties and sender mismatch."""
import numpy as np
import torch as t
from ink_select import top,counts,rotate_group

def tests():
    t.set_num_threads(1)
    t.manual_seed(42)
    rng=np.random.default_rng(42)
    n=100
    ink=np.zeros((n,49),bool)
    for i in range(n):
        ink[i,rng.permutation(49)[:i%50]]=True
    shift=rotate_group(t.tensor(ink))
    ref=np.empty_like(ink,dtype=int)
    checks=0
    for i,row in enumerate(ink):
        for group in [row,~row]:
            ids=np.where(group)[0]
            ref[i,ids]=np.roll(ids,-1)
    assert np.array_equal(shift.numpy(),ref)
    for length,k in [(33,1),(63,21),(201,200),(217,100),(421,200)]:
        G=t.randint(-2,3,(length,12)).float()
        streams=t.randint(-1,2,(3,n,49,12)).float()
        packed=[]
        for x in streams:
            ids,tied=top(G,x,k)
            s=x.numpy()@G.numpy().T
            expect=np.argsort(-s,axis=2,kind="stable")[:,:,:k]
            assert np.array_equal(np.sort(ids.numpy(),axis=2),np.sort(expect,axis=2))
            assert tied>0
            packed.append(ids)
        scores=counts(*packed,shift,length).numpy()
        B,C,P=[u.numpy().tolist() for u in packed]
        for i in range(n):
            for p in range(49):
                q=ref[i,p]
                a,b,d=map(set,[B[i][p],C[i][p],P[i][p]])
                expected=[len((b&d)-a),len(b&d),len((d-a)&(set(C[i][q])-set(B[i][q])))]
                assert expected==scores[i,:,p].tolist()
                checks+=3
    print("cyclic control",ref.size,"sets and counts",checks)

if __name__=="__main__":tests()
