"""Recover the three frozen cache products, preserving byte identity in a fresh session."""
import sys
import json
from experiments.ext1_visual_error_audit import capture as io
from experiments.ext1_visual_error_audit.mvp import freeze, multiplicity


def run(role):
    assert role in ("sketch", "photo")
    io.setup()
    ini = json.loads((io.OUT/"zero.json").read_bytes())
    assert ini["seen"]==0 and ini["split"]=="sketchy_1"
    if not (io.META/(role+".pt")).exists():
        io.run(role)
    assert io.sha(io.META/(role+".pt")) == ini["tensors"][role]
    print("original tensors verified",role,flush=True)
    if not (io.META/(role+"-values.json")).exists():
        freeze.freeze(role)
    for filename, model in (("mvp-fields",role+"-values"), ("mvp-multiplicity","multiplicity-"+role)):
        spec = json.loads((io.OUT/(filename+".json")).read_bytes())
        expect = next(x for x in spec["frozen"] if x["role"]==role)
        if filename=="mvp-multiplicity" and not (io.META/(model+".json")).exists():
            multiplicity.encode(role,spec["commit"])
        assert io.sha(io.META/(model+".pt")) == expect["sha256"]
        print("verified",model,flush=True)
    print("ready recovery",role,flush=True)


if __name__=="__main__":
    run(sys.argv[1])
