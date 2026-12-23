# Cùng một photo vừa hữu ích vừa gây nhiễu

22/12/2026 · `research/photo-leader-mass` trên `4922e206` · 2 Tesla T4 · Sketchy Ext‑1 phát triển · [Thiết kế](role_influence-plan.md) · [GPU 0](../../../experiments/ext1_pair_replay/role_binfluence.py) · [GPU 1](../../../experiments/ext1_pair_replay/role_ninfluence.py) · [CPU](../../../experiments/ext1_pair_replay/role_influence_report.py) · [Số liệu](role_influence.txt) · [B1 và W₀](role_binfluence.npz) · [Z](role_ninfluence.npz)

Với từng photo, áp dụng [can thiệp tên đầu](role_leader.md) cho riêng ảnh đó. Tách thay đổi AP trung bình do ảnh thuộc lớp sai và do ảnh thuộc lớp đúng. Gọi ảnh có xung đột nếu hai lượng này lần lượt dương và âm. Tỷ trọng bên dưới bằng tổng phần dương ở nhóm xung đột chia tổng phần dương ở mọi photo khi đóng vai ảnh sai. Đây là tỷ lệ trong phép thay từng ảnh, không phải phần trăm lỗi của mô hình. Tính lại trực tiếp AP sau 328 lần dịch chuyển để kiểm tra công thức, sai số tối đa dưới 3 × 10⁻¹⁶.

| Hệ | Photo xung đột | Tỷ trọng | Số ảnh chọn | Gain cộng từng ảnh | Gain chạy chung có nhãn |
|---|---:|---:|---:|---:|---:|
| B1 | 12.996 | 96,41% | 3.586 | +0,111 | +0,116 |
| W₀ | 7.749 | 83,36% | 3.632 | +0,611 | +0,723 |
| Z | 12.849 | 97,34% | 4.470 | +0,516 | +0,644 |

Chọn ảnh khi tổng thay đổi của nó dương với cách chèn bất lợi khi hòa điểm tại đích, giữ thứ tự nếu điểm không đổi. Khi đổi sang chèn có lợi, tỷ trọng lần lượt là 96,41%, 83,36%, 97,05%. Gain của Z thành +0,646. B1 và W₀ thay đổi dưới 0,001. AP không cộng tính, nhất là khi thay đổi nhiều vị trí.

Nhãn chỉ dùng để chẩn đoán. Cùng tập truy vấn vừa chọn ảnh vừa đo hiệu ứng. Bootstrap trong tệp số liệu giữ cố định lựa chọn này. Không suy ra hiệu năng ngoài mẫu, cận tối ưu chung, hay một nguyên nhân duy nhất của domain gap. Dừng hướng hạ riêng ưu thế tên đầu. Câu hỏi còn mở là liệu một biểu diễn giữ được các chi tiết mà hai truy vấn cùng tên cần phân biệt có khắc phục được xung đột hay không.
