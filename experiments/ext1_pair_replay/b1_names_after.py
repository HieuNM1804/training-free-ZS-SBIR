"""Recreate word membership annotations from the existing public tokenizer, post scoring."""
import io,json,contextlib
from .role_readspread_report import d,p,sha


def render():
    with contextlib.redirect_stdout(io.StringIO()):
        from .role_conditioned_report import vocab,names
    values = dict(indices={str(k):vocab.index(k) if k in vocab else -1 for k in names},
                  tokenizer_indices=sha(p.with_name('native_ids.npy')),
                  words=sha(d.parents[2]/'baselines/text601_k8_sum/words.json'),
                  archive=sha(d/'role_conditioned.npz'))
    return json.dumps(values,ensure_ascii=False,indent=2,sort_keys=True)+'\n'


if __name__=='__main__':
    file = d/'role_b1coverage.json'
    file.write_bytes(render().encode('utf8'))
    print(file.name,sha(file))
