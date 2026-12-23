# Từ đứng đầu và bằng chứng nằm dưới hạng đầu

22/12/2026 · Sketchy Ext‑1 phát triển · [Giả thuyết](role_onepanel-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_bonepanel.py) · [CPU](../../../experiments/ext1_pair_replay/role_onepanel_report.py) · [Bảng](role_onepanel.txt) · [B1 và W₀](role_bonepanel.npz) · [Z](role_nonepanel.npz)

Đại lượng đo là AP khi bỏ nhóm chứa từ đứng đầu sketch trừ AP khi bỏ nhóm chứa tên đúng, tính trên [tập bất đồng](role_topblind.md) của từng baseline. Dương có nghĩa nhóm chứa tên đúng quan trọng hơn trong đối chứng này. Lấy trung bình hai hoán vị, bootstrap 5.000 lần theo 25 lớp, seed 42. D là tích hai phân bố trên phần từ điển còn lại, b là tổng xác suất photo trên phần đó. Chuẩn hóa sketch chỉ chia điểm của cả hàng cho cùng một số dương.

| Hệ | Sketch | Giữ photo cố định, D | Chuẩn hóa lại photo, D/b | Chênh ghép và khoảng 95% |
|---|---:|---:|---:|---:|
| B1 |4.737|11,52|Không áp dụng|Đối chứng khớp lại|
| W₀ |4.332|37,34 [26,27, 48,18]|15,85 [9,76, 22,72]|−21,49 [−28,41, −14,79]|
| Z |8.366|13,69 [7,91, 20,71]|10,92 [6,40, 16,65]|−2,77 [−4,62, −1,36]|

Tất cả AP gốc và 32 phép bỏ nhóm cũ khớp từng truy vấn khi chạy lại. Chuẩn hóa lại photo làm giảm chênh lệch. Khi giữ nguyên photo, việc xóa một nhóm ở sketch làm mất trực tiếp đóng góp của nhóm đó. Các truy vấn có từ dưới hạng đầu vẫn chứa thông tin hữu dụng cho xếp hạng. Chỉ từ kết quả này chưa xác định được tín hiệu nào giúp tìm chúng khi không có nhãn. Mức chênh trên tập con không phải gain của phương pháp. Không sử dụng lớp hay phân bố gallery để suy luận. Chưa đo độc lập.
