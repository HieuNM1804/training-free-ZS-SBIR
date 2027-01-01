"""Complete the missing Ext-2 tables on an identical array replay."""
import json
from pathlib import Path
from selcore import init,save
from ink_restore import archived
from cr_ballot import wait_for,file_hash
import ink_effect
import ink_regret
import ink_recheck

def recover(j):
    prior=wait_for("ink_rebuild",j)
    assert prior["native"]==archived("ink_retrieval",j)["sha"]
    info=wait_for("ink_qgrestore",j)
    ranks=archived("cr_qgrank",j)
    assert all(rec["sha"]==ranks[tag] for tag,rec in info["groups"].items())
    # Provide a reduced QG table. Only the test for zero hits is consumed.
    path=Path(f"ip_groups{j}.npz")
    assert file_hash(path)==info["sha"]
    dest=Path(f"cr_local{j}.npz")
    if not dest.exists():
        dest.hardlink_to(path)
    assert file_hash(dest)==info["sha"]
    def fetch(tag,split):
        assert split==j
        if tag=="cr_grade":
            return dict(sha=info["sha"])
        if tag=="ink_effect":
            return json.loads(Path(f"ink_effect_{j}.json").read_text())
        return archived(tag,split)
    ink_effect.wait_for=ink_regret.wait_for=ink_recheck.wait_for=fetch
    ink_effect.run(j)
    ink_regret.study(j)
    ink_recheck.run(j)
    hashes={k:file_hash(f"{k}_{j}.json") for k in ("ink_effect","ink_recheck","ink_regret")}
    save("ink_recover",j,dict(rebuild=prior["native"],groups=info["sha"],sha=hashes))

if __name__=="__main__":
    init()
    recover("2")
    print("DONE")
