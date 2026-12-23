# Giảm chênh lệch giữa hai tên đứng đầu ở photo

22/12/2026 · `research/photo-leader-mass` trên `4922e206` · hai Tesla T4 · 14.179 sketch, 17.100 photo Ext‑1 giữ trùng · [Đăng ký](role_leader-plan.md) · [GPU 0](../../../experiments/ext1_pair_replay/role_bleader.py) · [GPU 1](../../../experiments/ext1_pair_replay/role_nleader.py) · [Kiểm tra](../../../experiments/ext1_pair_replay/role_leader_report.py) · [Số liệu](role_leader.txt) · [B1 và W₀](role_bleader.npz) · [Z](role_nleader.npz)

Tính hai tên xếp đầu sau MLP cuối rồi kiểm tra thứ tự của chính hai tên này khi đọc CLS ngay trước MLP. Trên ảnh đảo thứ tự, đặt hai tên ngang nhau bằng cách hạ tên đầu tới tên thứ hai và bù đều để bảo toàn tổng. Giữ mọi chênh lệch khác giữa các tên ngoài tên đứng đầu. B1 dùng đáp ứng có dấu. Z và W₀ dùng xác suất. Mỗi hàng chỉ dùng một từ điển. Phép thay thế được thực hiện bằng hiệu điểm đại số tương đương. Cặp đối chứng trao đổi cờ đảo trong các cặp photo kề nhau cùng tên đầu theo chênh lệch cuối.

| Hệ | Photo đảo | Gốc | Sửa ảnh đảo | Đối chứng | Cận chỉ ảnh đảo | Cận mọi ảnh |
|---|---:|---:|---:|---:|---:|---:|
| B1 | 3.399 | 68,803 | 68,767 | 68,759 | 68,838 | 69,528 |
| W₀ | 2.813 | 74,587 | 74,543 | 74,550 | 74,866 | 79,183 |
| Z | 4.810 | 75,101 | 75,095 | 75,082 | 75,320 | 77,633 |

Mỗi điểm là hàm affine theo mức giảm. Mỗi cặp có điểm trong đoạn giữa hai đầu mút, kể cả sau ánh xạ đơn điệu của evaluator. Cho ảnh đúng lấy cực đại, ảnh sai cực tiểu, mọi hòa ưu tiên ảnh đúng. Không thể có thêm ảnh đúng trong bất kỳ tiền tố nào bằng một lựa chọn khác trong đoạn. AP toàn bộ vì thế bị chặn trên. Cận dùng nhãn và cho phép quyết định phụ thuộc truy vấn. Không dùng để công bố điểm phương pháp. Cận không áp dụng khi đảo hẳn thứ tự hoặc thay thêm các hướng khác.

Loại giả thuyết giảm chênh lệch chỉ trên ảnh đảo. CI95% bootstrap ghép theo 25 lớp của gain thực cả ba đều chứa 0. Với B1 loại cả họ đã định nghĩa dù biết nhãn. W₀ và Z cần kiểm tra liệu nhiều truy vấn có cùng cần hạ một photo hay không. Xem [kiểm tra từng photo](role_influence.md).
