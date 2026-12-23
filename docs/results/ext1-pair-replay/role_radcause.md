# Tác động của đổi thứ tự tên theo nhóm ảnh

23/12/2026 · `research/visual-direction-calibration` từ `4922e206` · Ext‑1 phát triển, Kaggle 2 T4. [Thiết kế](role_radcause-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_bradcause.py) · [CPU](../../../experiments/ext1_pair_replay/role_radcause_report.py) · [Bảng](role_radcause.txt).

Chỉ đổi thứ tự từ, bảo toàn dãy xác suất mỗi ảnh. Giữ nguyên 14.179 sketch và 17.100 ảnh, nhãn chỉ dùng ở evaluator. Tính AP khi thay điểm nhóm ảnh cùng lớp, khác lớp và cả hai. Mỗi phần đóng góp lấy trung bình qua hai thứ tự thay, tổng bằng thay đổi AP từng truy vấn. CI95 theo 5.000 lượt bootstrap cụm lớp ghép seed 42.

| Hệ | Ảnh cùng lớp | Ảnh khác lớp | Tổng |
|---|---:|---:|---:|
| W₀ |+0,146 [−2,084, 2,105]|−7,013 [−9,294, −4,959]|−6,867|
| Z |−7,617 [−10,385, −5,093]|−1,932 [−3,148, −0,829]|−9,549|

Chênh giữa hai phần đổi từ +7,159 sang −5,684. Hiệu Z trừ W₀ là −12,843 [−15,521, −10,193], âm ở cả 25 lớp. Đây là phân rã trên thang điểm gốc khi can thiệp nhân tạo. Điểm lai có dùng nhãn, chỉ có giá trị chẩn đoán. Thay đổi thang điểm đơn điệu có thể làm đổi phân rã dù không đổi hạng.

**Cập nhật.** [Đối chứng bất biến thứ hạng](role_radround.md) đảo chiều kết luận trên Z dù AP hai đầu không đổi. Không quy nguyên nhân riêng cho các nhóm ảnh từ bảng điểm lai này.
