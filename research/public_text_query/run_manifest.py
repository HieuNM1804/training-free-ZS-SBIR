"""Capture the exact immutable worker sources and runtime used for evaluation."""
from pathlib import Path
import hashlib,json,platform,sys
import torch

def capture(output,split,worker):
    root=Path(worker).resolve().parent
    files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.glob('*.py'))}
    record=dict(split=split,python=sys.version,platform=platform.platform(),torch=torch.__version__,
        cuda=torch.version.cuda,device=torch.cuda.get_device_name(),source_directory=str(root),
        sources=files,source_bundle_sha256=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest())
    output=Path(output);output.mkdir(exist_ok=True,parents=True)
    (output/(split+'-source-manifest.json')).write_text(json.dumps(record,indent=2))
    return record['source_bundle_sha256']
