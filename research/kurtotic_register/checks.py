import ast
from pathlib import Path
import torch
from reader import edit

def fixture():
    root=Path(__file__).parent;namespace={'torch':torch}
    for file,name in [('reference_utils.py','sign_max'),('reference_hook.py','activate_on_registers')]:
        tree=ast.parse((root/file).read_text())
        function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
        exec(compile(ast.Module(body=[function],type_ignores=[]),file,'exec'),namespace)
    raw=torch.randn(51,3,3072,generator=torch.Generator().manual_seed(42))
    indices=[4,109,2014];expected=[]
    for sample in raw.permute(1,0,2):
        result=sample[None].clone()
        namespace['activate_on_registers'](None,None,result,1,indices,1.0,'zero')
        expected.append(result[0])
    expected=torch.stack(expected,1);actual=edit(raw,indices,True)
    error=float((actual-expected).abs().max());assert error==0
    assert torch.equal(actual[0],raw[0])
    untouched=[i for i in range(3072) if i not in indices]
    assert torch.equal(actual[:,:,untouched],raw[:,:,untouched])
    deleted=edit(raw[:50],indices,False)
    assert torch.equal(deleted[0],raw[0]) and torch.count_nonzero(deleted[1:,:,indices])==0
    return dict(author_hook_max_error=error,cls_preserved=True,unselected_coordinates_preserved=True,deletion_fixture=True)
