from bridge84 import np,unit,heads

def fixture(joint,n):
    q=unit(np.array([[1.,0,0,0,0],[1,.6,0,0,0],[1,-.6,0,0,0]]))
    p=unit(np.array([[.1,0,1,0,0],[-.1,0,0,1,0]]))
    left,right=([4,4,4,-10],[2,3,3,-6]) if joint else ([3,-1,-1,-1],[0,0,0,0])
    logs=np.array([[3,1,1,-4],[0,10,-10,0],left,right],dtype=float)[:,np.arange(n)%4]
    logs+=np.random.default_rng(42).uniform(-.00001,.00001,logs.shape)
    basis=np.stack([q[0],np.eye(5)[1],*p])[:,:4]
    t=np.linalg.solve(basis,logs/100).T
    bank=np.column_stack([t,np.sqrt(1-(t*t).sum(1))]);np.testing.assert_allclose((bank*bank).sum(1),1.)
    return q,p,bank

for n in (4,32875):
 for joint in (False,True):
    q,p,t=fixture(joint,n);score=heads(q,p,t);gap=score[:,:,0]-score[:,:,1]
    expect=np.ones((5,3));expect[4,1:]=-1
    if not joint:expect[2,1:]=-1
    np.testing.assert_array_equal(np.sign(gap),expect)
    # Float32 KD transform and check including mix built before transformation.
    q,p,t=[x.astype('f') for x in (q,p,t)];raw=heads(q,p,t)
    # Each centered logit in this fixture is bounded by 20 in absolute value.
    # Fixed positive scale per diagnostic head; no change to direct CLIP or Z.
    assert max(abs((v@t.T*100)-(v@t.T*100).mean(1,keepdims=True)).max() for v in (q,p))<20
    raw[1]/=400;raw[2:4]/=20
    assert abs(raw).max()<=1
    mix=raw[4,1:].mean(0);kd=np.clip((raw+1)*.5,np.finfo('f').eps,1)
    np.testing.assert_array_equal(np.sign(kd[:,:,0]-kd[:,:,1]),expect)
    assert ((mix+1)*.5)[0]<((mix+1)*.5)[1]
    print(n,'joint' if joint else 'sketch','gap x n for q-only and full',np.round(gap[[2,4]]*n,5),'min KD gap',abs(kd[:,:,0]-kd[:,:,1]).min())
