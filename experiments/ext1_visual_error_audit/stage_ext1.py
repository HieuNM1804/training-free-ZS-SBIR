"""Recover only the byte-identical Sketchy Ext-1 inputs in a fresh Kaggle session."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import shutil


def stage():
    source = Path("/kaggle/input/datasets/b20dccn616nguynhutun/sketchy/Sketchy")
    root = Path("/kaggle/working/text-query-visual-fusion/run")
    info = json.loads(Path("results/zero.json").read_bytes())
    assert info["split"] == "sketchy_1" and info["seen"]==0 and len(info["classes"])==25
    dest = root/"sketchy_1"
    dest.mkdir(exist_ok=True,parents=True)
    rows = []
    for role,count in (("sketch",14179),("photo",17100)):
        paths = sorted(p.relative_to(source).as_posix() for cl in info["classes"]
                       for p in (source/role/cl).iterdir() if p.is_file())
        assert len(paths)==count
        h = hashlib.sha256("\n".join("/kaggle/working/clip-rank/sketchy/input/"+p
                                      for p in paths).encode()).hexdigest()
        assert h == info["coverage"][role], (h, role)
        rows.extend(["sketchy_1/"+p for p in paths])
        print(role,count,h,flush=True)
    # Keep every original row, even for files with identical bytes.
    def copy(row):
        src = source/row.split("/",1)[1]
        target = root/"pixels"/row
        target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():
            part = target.with_suffix(target.suffix+".partial")
            shutil.copyfile(src,part)
            assert part.stat().st_size==src.stat().st_size
            part.replace(target)
        assert target.stat().st_size==src.stat().st_size
    with ThreadPoolExecutor(24) as ex:
        for i in range(0,len(rows),4096):
            chunk=rows[i:i+4096]
            list(ex.map(copy, chunk))
            print(i+len(chunk),flush=True)
    (dest/"rows.json").write_text(json.dumps(rows))
    print("ready",len(rows),flush=True)


if __name__=="__main__":
    stage()
