# Khối cuối làm thay đổi hai loại thứ hạng khác nhau

18/12/2026 · research/redraw-angular-innovation · e04f01ef · Kaggle Tesla T4 · Ext‑1 phát triển · [Kế hoạch](role_crossangle-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_crossangle.py) · [CPU](../../../experiments/ext1_pair_replay/role_crossangle_report.py) · [Bảng và CI](role_crossangle.txt) · [Dữ liệu](role_crossangle.npz)

Đầu vào RGB cố định. Lấy b trước MLP cuối, q sau MLP. Hướng i và độ lớn j là logits i nhân với tỷ số độ lệch chuẩn có trọng số μ của j và i. Chỉ dùng thay đổi này để kiểm tra cơ chế. Giữ nguyên mọi photo. Mỗi truy vấn có trọng số bằng nhau ở cả ba cột. Cột cuối so ảnh nguồn với lần lượt 99 ảnh nguồn khác cùng lớp, hòa tính nửa. [Phép đo trước](role_preference.md) cân đều nguồn nên khác cột này.

| Hướng | Độ lớn | mAP | P@100 | Thắng trong lớp (%) |
|---|---|---:|---:|---:|
| b | b |75,522|78,350|54,260|
| b | q |75,360|78,907|53,971|
| q | b |77,658|79,078|55,213|
| q | q |78,014|80,176|54,660|

Tác dụng của hướng lên AP là +2,136 [0,292, 4,193] với biên độ b và +2,654 [0,808, 4,652] với q. Đổi biên độ b sang q cho −0,162 [−0,577, 0,255] và +0,356 [−0,140, 0,814]. Tương tác +0,518 [0,315, 0,712]. Bác bỏ suy đoán giảm mAP từ giá trị phân biệt trung bình theo log từ. Bỏ hướng đổi biên độ.

Với hướng q, chuyển sang biên độ q giúp P@100 thêm 1,098 [0,522, 1,618] nhưng giảm khả năng phân biệt ảnh nguồn 0,553 [0,361, 0,752] điểm phần trăm. Hai chỉ số cũng trái dấu ở hướng b. Phép đo can thiệp trên z, chưa thể suy rộng sang mọi đầu đọc CLIP. Bootstrap ghép 25 lớp 5.000 lần seed 42. Hai trạng thái gốc tái lập tổng AP và P@100 từng lớp, q khớp cả mã băm từng truy vấn.

[Đối chiếu hai quy ước](role_weightcheck.txt) cho cả 25 lớp bằng [mã GPU](../../../experiments/ext1_pair_replay/role_weightcheck.py) và [bản kiểm tra](../../../experiments/ext1_pair_replay/role_weightcheck_report.py) theo [kế hoạch](role_weightcheck-plan.md). Điểm trực tiếp cho 54,65976% khi cân theo sketch, 54,92139% khi cân theo nguồn. Biến đổi 0,5(1+s) của bộ chấm trước khi so sánh tạo thêm hòa trên 2.051 trong 1.403.721 cặp, cho 54,66129% và 54,92252%. Thứ hạng chính thức không đổi.
