# Khi một từ chi phối, lựa chọn chung còn xuất hiện ở CLS

18/12/2026 · Ext‑1 phát triển · [Kế hoạch](role_concord-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_concord.py) · [Kết quả](role_concord.txt) · [Dữ liệu theo lớp](role_concord.npz) · [Đối chứng](role_preference.md)

Xét một cặp photo cùng lớp và hai bản vẽ lấy từ hai nguồn tương ứng. Trong 47,68% trọng số cặp, cùng một tọa độ đứng đầu cả bốn tích và chiếm hơn nửa của từng tích. Trong nhóm này 91,74% [89,79, 93,59] lần hai bản vẽ cùng chọn một photo theo z. Xét riêng các lần cùng chọn đó, khi thay đầu đọc hoặc can thiệp để chẩn đoán, thứ tự thay đổi như sau.

| Đầu đọc | Cùng chọn như cũ | Cùng đổi sang ảnh kia | Cả hai đúng | Cả hai sai |
|---|---:|---:|---:|---:|
| CLS gốc |56,84%|28,71%|10,95%|3,50%|
| Trừ đóng góp từ đứng đầu, giữ mẫu số |26,83%|54,26%|12,03%|6,88%|

CLS đã cùng chọn đúng photo mà z cùng chọn ở 56,84% [53,41, 60,38]. Hiệu tỷ lệ cả hai đúng trừ cả hai sai sau khi bỏ tọa độ là +5,15 [3,89, 6,53] điểm phần trăm. Trên cả nhóm có từ chi phối, tỷ lệ chọn nguồn tăng từ 51,03% lên 52,80%, chênh +1,76 [1,18, 2,37]. Đây là tỷ lệ trên cặp có biết nguồn và điều kiện theo đầu ra z. Phép trừ chỉ phục vụ chẩn đoán. Không quy toàn bộ lỗi cho text hay coi đây là mAP. Cơ chế cần giải thích vì sao ưu tiên cùng một ảnh lại có thể bền qua hai đầu đọc, đồng thời đổi theo lớp của truy vấn.

Tổng khối lượng khớp [phân nhóm gốc](code_dominance.md), sai khác trung bình ở tỷ lệ cùng chọn giữa double và float dưới 0,003 điểm phần trăm. CI bootstrap ghép 5.000 lần theo 25 lớp, seed 42.

[Hoán đổi đường truyền ở block cuối](role_splitpath.md) không xác nhận lỗi do riêng attention phía photo. Can thiệp ở sketch tăng khả năng chọn ảnh nguồn 0,36 điểm phần trăm, nhưng chỉ đổi +0,006 mAP.
