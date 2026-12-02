"""Validate split sets and metric implementation against archived KD-SBIR source."""
from pathlib import Path
import ast,hashlib,json
import os
P=Path(os.environ.get('SBIR_DATA_ROOT','/kaggle/working/clip-rank'))
EXPECTED={'model.py':'4e68173e81bbfb1021b240e6adf170f9ec7e03edcfdfcf67fa686921927990ab',
          'data_config.py':'1fff8cb3842eab8fd725dc493af0aa24c51bf78c0693eedc972ed6259ab81dca'}

def protocol():
    hashes={name:hashlib.sha256((P/'official'/name).read_bytes()).hexdigest() for name in EXPECTED}
    assert hashes==EXPECTED
    official=ast.parse((P/'official/model.py').read_text())
    local=ast.parse((P/'kd_eval.py').read_text())
    def function(tree):
        return next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_retrieval_metrics')
    assert ast.dump(function(official))==ast.dump(function(local))
    config=ast.parse((P/'official/data_config.py').read_text())
    expected=ast.literal_eval(config.body[0].value)
    actual=json.loads((P/'sketchy/classes.json').read_text())
    for split in ['sketchy_1','sketchy_2','tuberlin']:assert set(actual[split])==set(expected[split])
    return hashes
