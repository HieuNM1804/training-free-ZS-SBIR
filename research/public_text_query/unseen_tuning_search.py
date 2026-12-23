"""Declared exhaustive k grid and two rounds of local log-scale refinement."""
import math
SPLITS=['sketchy_1','sketchy_2','tuberlin']
KS=[2,4,8,16,32,64,128]
BETAS=[1,2,4,8,16,24,30,48,64,96,128]

def rank(row):
    return (-row['mAP'],-row['precision'],row['k'],abs(row['beta']-30),row['beta'])

def tasks(stage,rows):
    existing={(r['split'],r['k'],r['beta']) for r in rows};items=[]
    if stage==0:
        items=[(s,32,30) for s in SPLITS]
        items += [(s,k,b) for s in SPLITS for k in KS for b in BETAS if (k,b)!=(32,30)]
    else:
        for split in SPLITS:
            for k in KS:
                group=[r for r in rows if r['split']==split and r['k']==k]
                best=min(group,key=rank);grid=sorted({r['beta'] for r in group})
                center=best['beta'];index=grid.index(center)
                low=math.sqrt(center*grid[index-1]) if index else max(0.25,center/2)
                high=math.sqrt(center*grid[index+1]) if index+1<len(grid) else min(512,center*2)
                items.extend((split,k,round(beta,6)) for beta in [low,high])
    unique=[]
    for split,k,beta in items:
        key=(split,k,beta)
        if key in existing:continue
        existing.add(key)
        unique.append(dict(id=f's{stage}-{split}-k{k}-b{beta:g}',stage=stage,split=split,k=k,beta=beta))
    return unique

def select(rows):
    return {split:min([r for r in rows if r['split']==split],key=rank) for split in SPLITS}
