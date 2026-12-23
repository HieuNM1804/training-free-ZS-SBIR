"""Write the research report from the audited rows and the independent verification."""

import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile


def pct(x):
    return f"{float(x):.2f}".replace(".", ",")


def render(directory):
    with (directory / "comparison.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    main = "lexical-rank-calibration"
    table = {(v["project"], v["study"], v["arm"]): v for v in rows}
    single = [v for v in rows if v["diagnostic_only"] == "0" and v["pilot_only"] == "0"]
    smallest = lambda r: min(float(r["ext1_map"]), float(r["ext2_map200"]))
    closest = max(single, key=lambda r: (smallest(r), float(r["mean_map"])))
    best = max(single, key=lambda r: float(r["mean_map"]))
    def row(label, record):
        return f'| {label} | {pct(record["ext1_map"])} | {pct(record["ext2_map200"])} |'
    archive = directory / "evidence.zip"
    with ZipFile(archive) as z:
        canonical = json.loads(z.read("canonical.json"))
    (directory / "canonical.json").write_text(json.dumps(canonical, indent=2) + "\n", encoding="utf-8", newline="\n")
    cname = canonical["decision"]["closest"]
    pname = canonical["decision"]["primary"]
    stats = json.loads((directory / "audit.json").read_bytes())
    cross = json.loads((directory / "head-replay.json").read_bytes())
    with archive.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    replay = max(max(r["per_query_errors"].values()) for r in canonical["splits"].values())
    physical_error = max(max(cross[s]["source"]["mean_abs_per_query"]) for s in cross)
    report = [
        "# Phần nào của CLIP làm thay đổi thứ tự từ khi truy hồi sketch–photo?",
        "",
        "Trên cả hai split Sketchy, thay vector value của các patch bằng vector từ đúng photo nguồn giúp phục hồi thứ tự danh từ nhiều hơn thay trọng số attention. Đây là phép can thiệp có biết cặp đúng. Các kết quả truy hồi từ một sketch ở bảng đầu được tính độc lập với photo nguồn.",
        "",
        "## Truy hồi từ một sketch",
        "",
        "| Cùng một cấu hình trên hai split đầy đủ | Ext-1 mAP@all | Ext-2 mAP@200 |",
        "|---|---:|---:|",
    ]
    examples = [
        ("Phân bố từ qua patch × trung bình cosine B1 và cosine ảnh–ảnh", (main, "full", "base")),
        ("Làm mềm phân bố từ của sketch bằng căn bậc hai", (main, "full", "soft/query")),
        ("Chuẩn hóa từng bộ dò danh từ theo 4.096 photo seen rồi làm mềm", (main, "transport-full", "common_query/affine/soft_query")),
        ("Trung bình hai phân bố từ, B1 dùng 16 từ và β = 10", (main, "b1-full", "mixture/16/10")),
        ("Trung bình hình học hai phân bố từ, B1 dùng 601 từ và β = 10", (main, "b1-full", "log_pool/601/10")),
        ("Phân bố mềm và likelihood hiệp phương sai thị giác", (main, "factorial", "soft/half/joint")),
        ("B1 sau khi chọn k và β trên Sketchy, `" + pname + "`", ("distinct-b1-witness", "full", pname)),
    ]
    if pname != cname:
        examples.append(("Cấu hình gần ngưỡng nhất khi yêu cầu cả hai split đạt 75, `" + cname + "`",
                         ("distinct-b1-witness", "full", cname)))
    report.extend(row(label, table[key]) for label, key in examples)
    report.extend(["",
        f'Cấu hình gần ngưỡng nhất đạt {pct(closest["ext1_map"])} / {pct(closest["ext2_map200"])}. Có {sum(int(x["meets_both_full"]) for x in single)} cấu hình một sketch đạt ít nhất 75 trên cả hai split. Khi xét trung bình mAP, đối chứng tráo danh từ `{best["arm"]}` đứng đầu với {pct(best["mean_map"])}. Kết quả này làm yếu giả thuyết rằng loại chính danh từ đã trùng sẽ cải thiện truy hồi. [Toàn bộ mAP, precision và cờ đánh dấu chẩn đoán](comparison.csv)',
        "",
        "B1 tạo một vector text từ các từ công khai. Mỗi photo có một vector CLS và một vector tổng đóng góp của 49 patch trong block cuối. Hai cosine dùng tọa độ chuẩn hóa theo 4.096 photo seen. Tích vô hướng của hai phân bố trên 601 danh từ đo mức đồng thuận từ. Ở hàng trung bình hình học, mỗi từ nhận căn bậc hai của tích xác suất B1 và xác suất đọc từ patch của sketch, sau đó chuẩn hóa tổng về một. Đây là phép gộp xác suất thông thường.",
        "",
        "Ở cấu hình 75,80 / 74,93, phân bố từ dùng B1 với 601 từ và β = 10. Vector text để tính cosine B1 dùng 601 từ và β = 30. Điểm cuối bằng độ đồng thuận từ nhân với trung bình của cosine B1–photo và cosine patch–patch, rồi nhân với likelihood của hiệp phương sai thị giác. Precision là 79,43 P@100 trên Ext-1 và 72,87 P@200 trên Ext-2.",
        "",
        "Thí nghiệm loại từ xét riêng từng danh từ có thể đã tạo đồng thuận giữa sketch và photo. Trong `omit`, vector B1 dùng phần tổng các từ còn lại. Trong `orthogonal`, vector B1 được chiếu lên không gian trực giao với hướng của từ đó. Hàng `independent` dùng nguyên B1. Cùng một thuật toán tạo mọi biểu diễn từ một ảnh, và mỗi điểm chỉ phụ thuộc đúng cặp đang so. Hậu tố `density` nhân thêm exp(−KL) giữa hai hiệp phương sai thị giác của cặp. [Công thức và đối chứng tính tường minh](../../../tf_sbir/distinct_b1_witness.py)",
        "",
        "## Sai ở tên từ hay ở độ tin cậy?",
        "",
        "Giữ nguyên điểm B1, điểm ảnh–ảnh, danh sách gallery và mọi xác suất đã sắp thứ tự của sketch. Chỉ chuyển các xác suất đó sang thứ tự danh từ do ảnh đối chứng đưa ra. Ở phép đổi độ tin cậy, giữ thứ tự danh từ của sketch và chuyển các giá trị xác suất đã sắp từ ảnh đối chứng. Mỗi hàng dùng toàn bộ sketch và photo.",
        "",
        "| Can thiệp phía truy vấn | Ext-1 mAP@all | Ext-2 mAP@200 |", "|---|---:|---:|"])
    for n, label in (("observed", "Sketch gốc"), ("source/identity","Thứ tự từ của đúng photo nguồn"),
                     ("source/confidence","Độ tin cậy của đúng photo nguồn"), ("redraw/identity","Thứ tự từ của bản vẽ khác cùng photo"),
                     ("redraw/confidence","Độ tin cậy của bản vẽ khác cùng photo")):
        report.append(row(label, table[main,"intervention",n]))
    report.extend(["", "## Can thiệp tại block cuối của ViT-B/32",
        "", "Token CLS đi qua 11 block đầu. Ở block cuối, trước MLP, trạng thái của nó là tổng của hai vector 768 chiều. Vector thứ nhất gồm trạng thái CLS đi vào block, phần tự chú ý vào CLS và bias. Vector thứ hai là tổng các vector value của 49 patch sau trọng số attention và phép chiếu đầu ra. Thay một vector, giữ vector kia của sketch, rồi chạy chính MLP, LayerNorm và phép chiếu của CLIP. Lấy thay đổi logit của 601 từ để cập nhật thứ tự từ của sketch, giữ nguyên dãy xác suất đã sắp. Mỗi can thiệp trong bảng vẫn dùng cùng điểm B1 và cùng cosine ảnh–ảnh.",
        "", "| Nguồn của phần thay vào sketch | Ext-1 mAP@all | Ext-2 mAP@200 |", "|---|---:|---:|"])
    for key, label in (("observed","Sketch gốc"),("source/carrier","Trạng thái CLS từ photo nguồn"),
                       ("source/patch","Tổng patch từ photo nguồn"),("class_photo/patch","Tổng patch từ vật thể khác cùng lớp"),
                       ("wrong_photo/patch","Tổng patch từ photo khác lớp"),("seen_visual/patch","Tổng patch ước lượng từ các photo seen theo cosine của sketch")):
        report.append(row(label, table[main,"block",key]))
    report.extend(["", "Thay tiếp bên trong từng head cho biết phần nào của tổng patch mang thông tin. Hai pilot có 800 và 672 sketch, mỗi lớp 32 sketch, và dùng đủ gallery chính thức. “Hướng mỗi head” giữ độ dài vector 64 chiều do sketch tạo ra ở từng head. “Độ dài mỗi head” giữ hướng của sketch. Mọi hàng dùng photo nguồn dưới đây đều là chẩn đoán.",
         "", "| Phần từ photo nguồn của sketch | Ext-1 pilot | Ext-2 pilot |", "|---|---:|---:|"])
    for key, label in (("observed","Sketch gốc"),("source/attention","Trọng số attention, giữ value của sketch"),
                       ("source/values","Vector value, giữ attention của sketch"),("source/head_length","Độ dài vector của mỗi head"),
                       ("source/head_direction","Hướng vector của mỗi head"),("source/entire_message","Toàn bộ tín hiệu patch từ photo nguồn")):
        report.append(row(label, table[main,"head-pilot",key]))
    report.extend(["",
        "Khi dùng value của photo nguồn, từ đứng đầu trùng với từ đứng đầu của photo ở 60,63% / 63,69% sketch trên hai pilot. Khi chỉ dùng attention của photo, tỷ lệ là 26,38% / 27,68%. Chênh lệch mAP giữa hai can thiệp có khoảng bootstrap 95% theo lớp từ 10,08 đến 19,26 điểm ở Ext-1 và từ 12,39 đến 24,85 ở Ext-2. Tín hiệu giá trị của patch mang thông tin mà thứ tự danh từ của sketch đang thiếu. Vector value được hình thành từ các biểu diễn do 11 block trước tạo ra. Phép đo định vị con đường mang thông tin ở lần đọc cuối, còn bước sớm hơn tạo sai lệch cần được xác định riêng. [Hình can thiệp](last-block-interventions.pdf) · [Khoảng tin cậy và độ chính xác khôi phục từ theo hạng](diagnostics.json)",
        "",
        "## Novelty và phạm vi bằng chứng",
        "",
        "Các công trình trước đã tách đóng góp của token và head trong CLIP, đồng thời chỉ ra ảnh nền và vật thể đi kèm có thể làm lệch ghép cặp sketch–photo. Điểm cụ thể của phép đo này là giữ nguyên độ tin cậy từ vựng và hai điểm hình học trong tác vụ truy hồi, rồi thay riêng attention, value, hướng và độ dài từ một photo nguồn thật. Việc chuyển các thành phần từ photo seen sang sketch hiện cho điểm thấp hơn tín hiệu gốc trong phép thay tổng patch. Các kết quả này chưa chứng minh một phương pháp mới đạt mức đóng góp chính của hội nghị A*. [Gandelsman và cộng sự, ICLR 2024](https://arxiv.org/abs/2310.05916) · [Zhou và cộng sự, CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/papers/Zhou_Modeling_the_Visual_Ambiguity_of_Human_Sketches_CVPR_2026_paper.pdf)",
        "",
        "Hai đối chứng bổ sung đo hiệu chỉnh phân bố theo từng danh từ và xác suất hai ảnh chọn một từ qua cùng một nguồn nhiễu khi mức hỗ trợ trên patch thay đổi. Đối chứng lần lượt gồm phép tráo danh từ, giữ nguyên entropy, giả định độc lập và thay độ hỗ trợ theo từ bằng hằng số. Hiệu chỉnh phân vị và xác suất trùng trong mô hình lấy mẫu nhất quán đều đã có tiền lệ. [Bolstad và cộng sự](https://doi.org/10.1093/bioinformatics/19.2.185) · [Moulton và Jiang](https://arxiv.org/abs/1809.04052) · [Mã xác suất dùng bằng chứng chung](../../../tf_sbir/shared_noun_races.py)",
        "",
        "## Giao thức và tái lập",
        "",
        "Mọi lượt suy luận và chấm điểm chạy trên Kaggle offline, seed 42, cùng checkpoint OpenAI CLIP ViT-B/32 đóng băng. Mỗi miền dùng một prompt trên cùng 601 từ Open Images. Các đặc trưng dùng một ảnh gốc, các mốc là 4.096 photo seen chưa gắn nhãn. Ext-1 gồm 14.179 sketch và 17.100 photo, Ext-2 gồm 12.694 và 12.552. Mọi dòng trong gallery giữ đúng thứ tự chuẩn, kể cả 12 và 47 dòng photo trùng byte. Có một mốc seen trùng byte với ảnh đánh giá. Hai split Sketchy cùng tham gia thăm dò, có bốn lớp chung, 2.231 đường dẫn sketch và 2.205 đường dẫn photo chung. TU-Berlin dành cho cấu hình vượt ngưỡng trên hai split đầy đủ.",
        "",
        f'Gói lưu {stats["studies"]} nghiên cứu, {len(rows)} hàng điểm với cả đối chứng lặp lại, seed, SHA-256 và AP/precision cho từng truy vấn. Hai chương trình dựng lại độc lập tín hiệu patch của đúng photo nguồn trên pilot. Chênh lệch tuyệt đối trung bình lớn nhất trên hai metric và hai split là {physical_error:.2g} theo thang 0–1. Khi đổi GPU giữa hai split và chấm lại nhánh B1 đã khóa bằng evaluator KD-SBIR trên mọi truy vấn, sai khác lớn nhất với AP/precision đã lưu là {replay:.2g}. SHA-256 gói là `{checksum}`. [Gói bằng chứng](evidence.zip) · [Kiểm tra ảnh gốc và mã nguồn](audit.json) · [So hai cách dựng tín hiệu patch](head-replay.json) · [Chấm lại và quyết định trước TU](canonical.json)',
        "",
        "Để tái lập, dùng cache đường dẫn và ảnh chuẩn của nghiên cứu B1. Mỗi nghiên cứu có checkout mang tên trường `project` bên dưới `/kaggle/working` và thư mục `results` riêng. Mã có SHA tương ứng nằm trong `source/<project>` của ZIP. Dựng mốc và cache một lần, sau đó chạy module `study` của từng nhánh cho `--phase pilot`, `--shortlist` rồi `--phase full`. Hai module `block_interchange` và `head_interchange` nhận `--split sketchy_1` hoặc `sketchy_2`. Hàng `pilot_only` và `diagnostic_only` ở CSV cho biết phạm vi của từng kết quả. [Giao thức và cache B1](../baseline1-image-image-75/README.md) · [Mã kiểm tra và đóng gói](../../../experiments/lexical_rank_calibration/bundle.py)",
        ""])
    (directory / "README.md").write_text("\n".join(report), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    render(Path(__file__).resolve().parents[2] / "docs/results/lexical-rank-calibration")
