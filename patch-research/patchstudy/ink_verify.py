"""Independent real-image and score checks. Re-evaluate the declared estimands."""
from allpatch import Images,AllPatches,paths,load
from cr_ballot import wait_for,file_hash,panels
from selcore import *

def plurality(lists,gl,nc):
    rows=gl[lists].astype(np.int32)
    n=rows.shape[-1]
    flat=rows.reshape(-1,n)
    h=np.bincount((flat+np.arange(len(flat))[:,None]*nc).ravel(),minlength=len(flat)*nc).reshape(-1,nc)
    votes=h.argmax(1)
    votes[(h==h.max(1,keepdims=True)).sum(1)>1]=-1
    return votes.reshape(rows.shape[:-1])

def labels(j,gl,nc):
    part=panels(len(gl))
    a,b=[],[]
    prop=wait_for('cr_propose',j)
    for name,target in [('a',a),('b',b)]:
        file=f'cr_indices_{name}{j}.npy'
        assert file_hash(file)==prop[name]['sha']
        ref=np.load(file,mmap_mode='r')
        L=gl[part[name][0]]
        for i in range(0,len(ref),128):
            target.append(plurality(ref[i:i+128,0],L,nc))
    return np.concatenate(a),np.concatenate(b)

def verify_score(s,x,y,mask):
    # x and y are stable true / stable false masks among positions with ink.
    eligible=x.any(1)&y.any(1)
    out=[];hits=[]
    for i in np.flatnonzero(mask):
        positives=np.flatnonzero(x[i])
        negatives=np.flatnonzero(y[i])
        valid=np.flatnonzero(s[i,3]>0)
        chosen=valid[np.argmax(s[i][:,valid],axis=1)]
        hits.append(np.r_[x[i,chosen[:4]],x[i,chosen[4:]].mean(),len(positives)/len(valid)])
        if eligible[i]:
            d=s[i][:,positives,None]-s[i][:,None,negatives]
            z=(np.sign(d)+1)*.5
            per=z.mean((1,2))
            out.append(np.r_[per[:4],per[4:].mean(),.5])
    return np.mean(out,0)*100,np.mean(hits,0)*100,len(out)

@t.inference_mode()
def verify(j,model):
    measure=wait_for('ink_measure',j)
    scores=wait_for('ink_scores',j)
    enc=wait_for('ink_encode',j)
    names,g,gl,q,Y=paths('sketchy_'+j)
    base=wait_for('cr_grade',j)
    assert file_hash(f'cr_local{j}.npz')==base['sha']
    prev=np.load(f'cr_local{j}.npz')
    assert np.array_equal(prev['y'],Y.numpy())
    file=f'ink_frozen{j}.npz'
    assert file_hash(file)==scores['frozen']
    z=np.load(file)
    s=z['values']
    # Recreate both interventions by ordinary independent per-block loops.
    assert file_hash(f'ink_vec{j}.npy')==enc['vec']
    vec=np.load(f'ink_vec{j}.npy',mmap_mode='r')
    src=np.load(f'ce_tokens{j}.npy',mmap_mode='r')
    maps=np.random.default_rng(42).permutation(1024)
    eps=0.
    for i in np.linspace(0,len(q)-1,9).astype(int):
        original=Images(q)[i].numpy()
        a,b=original.copy(),original.copy()
        for r in range(7):
            for c in range(7):
                sl=np.s_[32*r:32*(r+1),32*c:32*(c+1)]
                patch=original[sl]
                a[sl]=patch.reshape(1024,3)[maps].reshape(32,32,3)
                b[sl]=patch[::-1,::-1]
                assert (255-patch).sum()==s[i,3,r*7+c]
        for img,reference in [(original,src[i,1:]),(a,vec[i,0]),(b,vec[i,1])]:
            tok=model.one(t.tensor(img,device='cuda'))[0][1:].cpu().numpy()
            eps=max(eps,float(np.abs(tok-reference).max()))
    assert eps<5e-5
    y=Y.numpy()
    left,right=labels(j,gl.numpy(),len(names))
    same=(left==right)&(left!=-1)&(s[:,3]>0)
    good=same&(left==y[:,None])
    bad=same&~good
    vals=prev['full']
    hard=(vals[:,-1,2]==0)&(vals[:,-2,2]==0)
    output={}
    for name,h in [('miss',hard),('all',np.ones(len(y),bool))]:
        auc,hit,n=verify_score(s,good,bad,h)
        assert n==measure[name]['auc']['n']
        error=[float(np.max(np.abs(v-measure[name][k]['mean']))) for v,k in [(auc,'auc'),(hit,'hit')]]
        assert max(error)<1e-5
        output[name]=dict(n=n,error=error)
    output.update(max_token_diff=eps,images=9)
    save('ink_verify',j,output)

if __name__=='__main__':
    init()
    with t.inference_mode():
        model=AllPatches(load())
        for j in '12':verify(j,model)
    print('DONE')
