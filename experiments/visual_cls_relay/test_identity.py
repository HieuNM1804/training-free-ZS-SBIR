"""Only synthetic tensors. No model, checkpoint, images, scores or data."""
import numpy as np
rng=np.random.default_rng(42)
def soft(x):
    e=np.exp(x-x.max(-1,keepdims=True))
    return e/e.sum(-1,keepdims=True)
for scale in (.1,1.,10.):
    logits=scale*rng.normal(size=(3,12,49,50))
    value=rng.normal(size=(3,12,50,64))
    prob=soft(logits)
    g=prob[...,:1]
    local=soft(logits[...,1:])@value[:,:,1:]
    bar=(g*local).sum(2,keepdims=True)/g.sum(2,keepdims=True)
    info=g*(value[:,:,:1]-bar)
    mix=g*(bar-local)
    native=prob@value
    m=native-info
    k=np.eye(49)*(1-g)+(g@g.swapaxes(-1,-2))/g.sum(2,keepdims=True)
    for a,b in [(native,local+info+mix),(native-info-mix,local),(native-mix,local+info),(m,k@local),(m.sum(2),local.sum(2)),(k.sum(-1),1),(k.sum(-2),1)]:
        np.testing.assert_allclose(a,b,rtol=0,atol=1e-12)
    print(scale,abs(native-local-info-mix).max(),abs(m.sum(2)-local.sum(2)).max())
