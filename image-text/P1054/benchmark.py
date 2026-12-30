import csv, numpy as np


def rows(name):
    with open(name, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


r = rows("../P865/scores.csv")
a = rows("../P1052/scores.csv")
control = rows("../P236/scores.csv")
sweep = rows("../P237/temperature.csv")
ks = rows("../P237/k.csv")
labels = []
vals = []
for k in (1, 2):
    v = [x for x in r if int(x["ext"]) == k]
    b = [
        x
        for x in a
        if int(x["split"]) == k
        and x["cut"] == ["all", "200"][k - 1]
        and 16 <= int(x["index"]) < 32
    ]
    assert len(b) == 16
    titles = [x["sketch"] + " / " + x["gallery"] for x in v[:9]] + [
        x["method"] + " drawing 90" for x in b
    ]
    if labels:
        assert titles == labels
    labels = titles
    vals.append([float(x["mAP"]) for x in v[:9]] + [float(x["map"]) for x in b])
    assert len(vals[-1]) == 25
    assert len([x for x in control if int(x["split"]) == k]) == 36
score = np.array(vals).T
gain = score - score[0]
assert gain.min(1).argmax() == 16
with open("fixed25.csv", "w", newline="", encoding="utf8") as f:
    out = csv.writer(f, lineterminator="\n")
    out.writerow("index method Ext1 Ext2 delta1 delta2 min_gain".split())
    for i, label in enumerate(labels):
        out.writerow([i, label, *score[i], *gain[i], min(gain[i])])
print("fixed maximin", labels[16], score[16])
assert len(ks) == 32 and len(sweep) == 46
for s in ["dot", "cos"]:
    t = max([u for u in sweep if u["metric"] == s], key=lambda u: float(u["avg"]))
    print(s, t["K"], t["beta"], t["alpha"], t["Ext1_APall"], t["Ext2_AP200"])
for i in range(2):
    a = np.load(f"derived{i}.npz")
    low = a["oracle25"] < 50
    loss = 100 - a["z"]
    print("hard share", sum(loss[low]) / sum(loss), "thresholds", sum(low), len(low))
