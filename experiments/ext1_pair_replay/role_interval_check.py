"""Independent exhaustive check for the single-sided rank bound, allowing ties."""
from itertools import combinations_with_replacement, product, permutations
from fractions import Fraction


def run():
    intervals=tuple(combinations_with_replacement(range(3),2))
    orders=list(permutations(range(4)))
    def ap(order,h):
        ranks=[i for i,j in enumerate(order,1) if h[j]]
        return sum(Fraction(j,r) for j,r in enumerate(ranks,1))/len(ranks)
    def feasible(order,boxes):
        x=2
        for j in order:
            low,high=boxes[j]
            x=min(x,high)
            if x<low:return False
        return True
    def cap(boxes,h):
        P=sorted((r for (l,r),y in zip(boxes,h) if y),reverse=True)
        N=[l for (l,r),y in zip(boxes,h) if not y]
        return sum(Fraction(j,j+sum(x>t for x in N)) for j,t in enumerate(P,1))/len(P)
    count=0
    for h in product((0,1),repeat=4):
        if sum(h) in (0,4):continue
        by_ap=sorted(((ap(o,h),o) for o in orders), reverse=True)
        for boxes in product(intervals,repeat=4):
            best=next(v for v,o in by_ap if feasible(o,boxes))
            assert best==cap(boxes,h),(h,boxes,best,cap(boxes,h))
            count+=1
    assert count==18144
    print(count,'rank interval cases OK including ties')

if __name__=='__main__':run()
