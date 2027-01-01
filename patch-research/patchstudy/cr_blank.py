"""Post-hoc controls for the leading wrong class. No retrieval changes."""
from cr_classes import leader,summation
from cr_grade import groups,read_rank
from cr_ballot import wait_for,file_hash,panels,lists,tie_order
from allpatch import AllPatches,Images,load,paths,data
from selcore import *

def mode(hist):
    return int(hist.argmax()) if (hist==hist.max()).sum()==1 else -1

def blank_stats(tokens,photos,k,labels,nc):
    perm=t.as_tensor(tie_order(len(photos)),device='cuda')
    ix,_=lists(photos[perm],tokens,k,perm)
    count=summation(labels[ix].long(),nc)
    winners=leader(count)
    per=summation(ix.flatten(1),len(labels))
    same=summation(labels.long().expand(len(ix),-1),nc,per*(per-1)//2)
    pairs=(count.sum(1).square()-count.square().sum(1))//2-same
    return ix,winners,leader(pairs)

def inspect(major,white,patch,lead,mask,y,ink,names,gl):
    labels=lead[mask]
    truth=y[mask]
    wrong=(labels>=0)&(labels!=truth)
    wr=np.bincount(labels[wrong],minlength=len(names))
    top=mode(wr)
    assert top>=0
    frequent=sorted(range(len(wr)),key=lambda c:-wr[c])[:4]
    out=dict(n=len(labels),wrong=int(wrong.sum()),mode=names[top],
             top_wrong=[[names[i],int(wr[i])] for i in frequent],
             mode_photo_share=float((gl==top).mean()),
             match_wrong_white=int(((labels==major)&wrong).sum()))
    # Report the class that won the white input, even when it differs from the error mode.
    out['white_class']=names[major] if major>=0 else None
    out['mode_count']=int(wr[top])
    Z=patch[mask]
    I=ink[mask]
    W=white[None,:]
    Y=truth[:,None]
    for tag,h in [('all',I>=0),('white',I==0),('drawn',I>0)]:
        same=(Z==W)&(W>=0)
        bad=same&(Z!=Y)
        correct=Z==Y
        def avg(b):return float(b[h].mean()) if h.any() else None
        out[tag]=[int(h.sum()),avg(I),avg(same),avg(bad),avg(correct),avg(Z==top)]
    return out

@t.inference_mode()
def measure(j,tokens):
    grades=wait_for('cr_grade',j)
    co=wait_for('cr_classes',j)
    prop=wait_for('cr_propose',j)
    assert file_hash(f'cr_class_local{j}.npz')==co['sha']
    assert file_hash(f'cr_local{j}.npz')==grades['sha']
    assert file_hash(f'photo{j}.npy')==prop['photos']
    photos=t.tensor(np.load(f'photo{j}.npy').T,device='cuda').contiguous()
    parts=panels(len(photos))
    # Freeze all lists on the constant RGB controls before class analysis.
    controls={}
    for key,(ids,k) in parts.items():
        perm=t.as_tensor(tie_order(len(ids)),device='cuda')
        ix,_=lists(photos[ids][perm],tokens,k,perm)
        controls[key]=ix
    names,files,L,q,Y=paths('sketchy_'+j)
    y=Y.numpy()
    z=np.load(f'cr_local{j}.npz')
    v=np.load(f'cr_class_local{j}.npz')
    assert np.array_equal(y,z['y']) and np.array_equal(y,v['y'])
    h=hashlib.sha256()
    inputs=[]
    for raw in data.threaded_batches(Images(q),96,5,True):
        h.update(memoryview(raw.numpy()).cast('B'))
        X=raw.view(len(raw),7,32,7,32,3)
        I=(255-X).sum((2,4,5)).view(len(raw),49)
        inputs.append(I)
    assert h.hexdigest() in Path('ce_cache.log').read_text()
    ink=t.cat(inputs).numpy()/(32*32*3*255)
    out=dict(names=names,levels=[255,127,0],rgb=h.hexdigest(),
             patch_fields=['count','avg_ink','same_as_white','same_wrong_as_white','correct','mode_rate'])
    for key,(ids,k) in parts.items():
        lab=L[ids].cuda()
        ix,pred,overall=blank_stats(tokens,photos[ids],k,lab,len(names))
        assert t.equal(ix,controls[key])
        b=pred.cpu().numpy()
        primary=overall.cpu().numpy()
        lead=v[key][:,0,4].astype(int)
        # Only the top class on each saved patch list is examined.
        raw=read_rank(f'cr_indices_{key}{j}.npy',prop[key]['sha'])
        cols=[]
        for i in range(0,len(y),192):
            take=t.tensor(raw[i:i+192,0],device='cuda',dtype=t.long)
            cols.append(leader(summation(lab[take].long(),len(names))).cpu())
        patch=t.cat(cols).numpy()
        assert np.array_equal((patch==y[:,None]).sum(1),v[key][:,0,6])
        summary={'flat_leader':[names[c] if c>=0 else None for c in primary],
                 'flat_patch_counts':[np.bincount(row+1,minlength=len(names)+1).tolist() for row in b],
                 'flat_patch_ids':b.tolist()}
        for group,mask in groups(z[key]).items():
            summary[group]=inspect(int(primary[0]),b[0],patch,lead,mask,y,ink,names,L[ids].numpy())
        out[key]=summary
        print('checked flat controls',j,key,flush=True)
    save('cr_blank',j,out)

if __name__=='__main__':
    init()
    with t.inference_mode():
        model=AllPatches(load())
        tokens=t.stack([model.one(t.full((224,224,3),c,dtype=t.uint8,device='cuda'))[0][1:] for c in (255,127,0)])
        assert tokens.shape==(3,49,512)
        for j in '12':measure(j,tokens)
    print('DONE')
