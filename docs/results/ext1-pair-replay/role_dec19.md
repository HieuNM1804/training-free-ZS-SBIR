# Độ tin cậy của photo phụ thuộc cách đọc CLIP

19/12/2026 · Ext‑1 phát triển · ViT‑B/32 khóa · `4922e206` · Kaggle T4. Không kiểm tra lại TU hay Ext‑2. [Bảng chuyển tập cũ](../z-transfer/README.md).

## Hai kết quả cần phân biệt

Với posterior p, prior μ và biểu diễn z_i = c p_i / √μ_i, ta có

$$\log\|z\|_2 = \log c + \tfrac12\log\sum_i p_i^2/\mu_i = \log c + \tfrac12 D_2(p\|\mu).$$

D₂ là phân kỳ Rényi bậc hai. Trong một truy vấn cố định, thứ hạng theo tích vô hướng của z tương đương thứ hạng theo log cosine cộng nửa D₂ của photo nếu tích dương. Đây là đẳng thức để phân tích, không cộng nhánh khi chạy. Độ dài phản ánh mức lệch khỏi prior. Nó chưa đo xác suất photo đúng cho một sketch cụ thể.

[Can thiệp MLP](role_paireddonor.md) cho thấy cùng phép đổi miền làm hiệu mAP đảo dấu khi thay cosine bằng phép đọc tuyến tính qua text. [Phân rã cực](role_donorpolar.md) chưa đủ để chỉ quy cho một thành phần. [Chuẩn hóa](role_euclidread.md) giúp đọc tuyến tính và làm hại z. [Phân rã bằng nhãn](role_normfactor.md) cho thấy tác dụng dương của phần chênh log chuẩn trong từng lớp tập trung ở ảnh sai. Không có bằng chứng rằng nó giúp tìm đúng ảnh gốc giữa các đối tượng cùng lớp.

## Mức phụ thuộc vào một số lớp

[Kiểm tra CPU](../../../experiments/ext1_pair_replay/role_classcheck.py) · [Kết quả](role_classcheck.txt). Tính 2.300 trung bình chẩn đoán trên 22 lớp truy vấn, giữ nguyên mọi photo. Phần do ảnh sai của z từ +3,124 đến +3,920 mAP, phần do ảnh đúng từ −0,624 đến −0,372. Tổng từ +2,646 đến +3,359. Đây là thành phần sẵn có trong z so với chuẩn hóa L2. Các tập con chồng lấn và không chứng minh chuyển tập.

[Thử giữ từ thắng qua MLP](role_survival.md) kém trung bình logit từ 0,034 đến 0,408 trên mọi tập con. So với z, khoảng từ −1,026 đến +0,332. Loại ứng viên. Mọi số liệu có dùng nhãn hoặc ảnh cho chỉ để phân tích.

[Đối chứng hoán đổi độ dài giữa các ảnh cùng lớp](role_normperm.md) kiểm tra hiệu ứng khi giữ nguyên phân bố chuẩn.

[Phân rã theo nhóm từ](role_normgroup.md) cho thấy độ tập trung trong hai nhóm đóng góp 2,741 trong 3,187 điểm khi cố định trung bình log chuẩn từng lớp.

[Đối chứng độ gần nghĩa](role_coherence.md) không dự báo ít lỗi hơn ở các cặp đã ghép.

## So sánh với cùng tài nguyên văn bản

[Phân tích ghép theo lớp](../../../experiments/ext1_pair_replay/role_fairdiff.py) · [Bảng](role_fairdiff.txt) · [Kiểm tra B1 mở rộng](refine_audit.md) · [Kiểm tra độ sâu thứ hạng](role_metricshift.txt).

| Mốc Ext‑1 | mAP | z trừ mốc [CI95] | Lớp tăng |
|---|---:|---:|---:|
| B1, 601 tên |68,803|+9,211 [5,612, 13,245]|22|
| B1 × W₀ |74,668|+3,346 [0,616, 6,883]|13|
| Cùng 33.121 từ, prior đều U |75,190|+2,824 [0,616, 4,947]|18|
| Cùng hướng, chuẩn L1 |74,594|+3,420 [1,699, 5,299]|18|
| Xáo prior một lần |73,216|+4,798 [2,143, 7,332]|19|

z đạt 78,014 mAP. Với cùng từ và prior đều, mức chênh phụ thuộc độ sâu. Ở mAP@200, z đạt 81,106 so với 81,005 của U. Các hiệu là các phép đối chiếu riêng, không cộng dồn. 5.000 bootstrap ghép lớp với seed 42, gallery cố định, chưa điều chỉnh sau khám phá. Dùng Ext‑1 để phát triển nên không diễn giải đây là một kiểm định độc lập.
