from relocate5_model import blocks,reorder,t
t.set_num_threads(1); t.manual_seed(42)
x=t.randint(256,(224,224,3),dtype=t.uint8); ids=t.tensor([48,9,0,6,36]); grid=t.arange(49)[None]
ij=ids[t.triu_indices(5,5,offset=1).T];a=blocks(x);y=reorder(a,ij,grid)
for k,(i,j) in enumerate(ij.tolist()):
    b=blocks(y[k]);assert t.equal(b[i],a[j]) and t.equal(b[j],a[i]);assert (a!=b).flatten(1).any(1).sum()==2
    assert t.equal(reorder(b,ij,grid)[k],x)
    assert t.equal(y[k,(i//7)*32:(i//7+1)*32,(i%7)*32:(i%7+1)*32],x[(j//7)*32:(j//7+1)*32,(j%7)*32:(j%7+1)*32])
print('verified 10 of 10 pairs, exact pixels, invertibility')
