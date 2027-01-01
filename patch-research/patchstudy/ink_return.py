"""Run the unchanged full position control after matching the pre-disconnection arrays."""
from cr_ballot import wait_for,file_hash
from ink_restore import archived
from selcore import init,save
import ink_bias

if __name__=="__main__":
    init()
    for j in "21":
        match=wait_for("ink_rebuild",j)
        assert match["choices"]==archived("ink_select",j)["sha"]
        assert match["native"]==archived("ink_retrieval",j)["sha"]
        ink_bias.wait_for=archived
        ink_bias.run(j)
        save("ink_return",j,dict(sha=file_hash(f"ink_bias_{j}.json"),**match))
    print("DONE")
