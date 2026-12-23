"""Validate exit probabilities of the frozen block and reproduce the original bound."""
import numpy as np
import json, torch
from . import escape as e

def main():
    raw=e.unit
    save=np.savez
    count=0
    min_exit=1.
    def check(x):
        nonlocal count,min_exit
        # Of calls to unit, only R has 49x49 trailing axes and zero columns.
        if x.ndim==3 and x.shape[-2:]==(49,49) and (x.sum(-2)==0).any():
            exits=x.sum(-1)
            assert torch.isfinite(exits).all() and exits.min()>1.e-30
            min_exit=min(min_exit,exits.min().item());count+=len(x)
        return raw(x)
    def confirm(path,**kw):
        with np.load(path) as old:
            for key in ('code','sketch','err'):
                assert kw[key]==old[key]
            diff=abs(kw['values']-old['values']).max().item()
            assert count==14179 and diff<1e-10
            info=dict(count=count,minimum=min_exit,delta=diff,source=e.io.sha(path),probe=e.io.sha(__file__))
            path.with_name('exit-check.json').write_text(json.dumps(info))
            print(info,flush=True)
    try:
        e.unit=check;np.savez=confirm
        e.run()
    finally:
        e.unit=raw;np.savez=save

if __name__=='__main__':main()
