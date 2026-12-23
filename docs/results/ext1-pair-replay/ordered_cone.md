# Giới hạn của cách gom patch giữ thứ tự attention

[Kế hoạch và công thức](ordered_cone-plan.md) · [Mã](../../../experiments/ext1_pair_replay/ordered_cone.py) · [Dữ liệu](ordered_cone.npz) · [Kiểm tra](../../../experiments/ext1_pair_replay/ordered_cone_report.py) · [Bootstrap](ordered_cone.txt)

Ext‑1 phát triển, CPU và T4 trên Kaggle, `research/ordered-patch-cone`, gốc `e04f01ef40504c31c564b8cfdf6853175ac83488`. Sau khi nhân attention riêng của từng head, xét mọi phép nhân thêm hệ số không âm trên các ô có nét theo thứ tự giảm dần của attention trung bình. Viết mỗi vector như tổng không âm của các tổng tiền tố. Một hỗn hợp 24 lớp sai có biên cao hơn lớp đúng trên mọi tổng tiền tố cũng thắng trên toàn bộ nón. Khoảng cách hai nghiệm đối ngẫu tối đa 1,48 × 10⁻¹⁵. Sai số KKT tối đa dưới 10⁻¹⁵. Không có trường hợp chưa phân định theo ngưỡng đã định. Dùng nhãn chỉ để chẩn đoán.

| Nhóm | Không thể thắng toàn bộ lớp sai | Chỉ cần một lớp chặn | Cosine với hướng đích khi biết số ô → chiếu tốt nhất |
|---|---:|---:|---:|
| 1.345 sketch khó |536 (39,85% [31,74, 48,19])|519|0,724 → 0,841|
| 13.402 sketch có phiếu đúng |1.328 (9,91% [7,42, 12,65])|1.279|0,896 → 0,940|

Tỷ lệ chặn không quá nửa theo tiêu chí đã định. Trong nhóm khó 536 sketch có chứng chỉ chiếm 3,19 [2,26, 4,27] điểm mất của F trên toàn bộ Ext‑1. Chiếu tối ưu về hướng đích có nhãn cho nhóm khó chỉ tăng 1,09 [0,78, 1,46] điểm quy toàn tập. Nếu biết đích và chiếu cho mọi sketch có phiếu thì tăng 3,58 [2,56, 4,69]. Các mức tăng này dùng nhãn. Chúng không phải trần AP. Biên trung bình theo lớp bỏ ảnh nguồn chỉ có ý nghĩa chẩn đoán. Các giới hạn trên không bao trùm việc đổi value, thứ tự, trọng số theo từng head hoặc các phép đọc phi tuyến.
