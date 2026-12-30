from pathlib import Path as P
import csv, re, hashlib

root = P("../../..").resolve()
folder = root / "ket-qua"
p = folder / "anh-anh"
work = root / ".method-worktrees"


def records():
    for f in sorted(
        set(
            [
                *folder.glob("*.md"),
                *p.rglob("*.md"),
                *folder.glob("[Pp][0-9]*/*.md"),
                *folder.glob("side-fp49-b1-z/*.md"),
                *folder.glob("prompt-B1-z/*.md"),
                *work.glob("*/docs/results/one-sketch/*.md"),
            ]
        )
    ):
        if f.parent.name == "P1054":
            continue
        data = f.read_bytes()
        s = data.decode("utf-8-sig", errors="replace")
        path = f.relative_to(root).as_posix()
        keys = [
            label
            for label, pat in [
                ("Z", "(?<![a-zA-Z])Z(?![a-zA-Z])|75[.,]10[01]"),
                ("derived", r"\bDD\b|P376|Route|N49|F49"),
                (
                    "text",
                    r"prompt|32[.,]875|text encoder|phân bố từ|từ điển|xác suất từ|lexical|token chữ|logit từ",
                ),
                ("control", r"oracle|hậu kiểm|theo nhãn|cận trên|chẩn đoán"),
            ]
            if re.search(pat, s)
        ]
        title = next((t.strip("# ") for t in s.splitlines() if t.strip()), "")
        title = re.sub(r"file:///.*", "", title)
        yield path, hashlib.sha256(data).hexdigest(), "+".join(keys), title[:110]


assert folder.exists() and work.exists(), "Requires the original research workspace"
rows = list(records())
print(len(rows), len(set(r[1] for r in rows)), sum("Z" in r[2] for r in rows))
print(
    [
        r[0]
        for r in rows
        if re.search(
            r"key|secret|token=|C:/|https:|(?:Admin|Bearer |ghp_|github_pat_)",
            r[3],
            re.I,
        )
    ][:12]
)
with open("reports.csv", "w", newline="", encoding="utf8") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["workspace_path", "sha256", "mentions", "heading"])
    w.writerows(rows)
