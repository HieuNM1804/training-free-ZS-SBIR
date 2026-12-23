# Thiên lệch giữa lớp và phần dư trong lớp photo

[Kế hoạch](partition_ap-plan.md) · [GPU](../../../experiments/ext1_pair_replay/partition_ap.py) · [Phân tích](../../../experiments/ext1_pair_replay/partition_ap_report.py) · [Dữ liệu](partition_ap.npz) · [Kết quả](partition_ap.txt)

Sketchy Ext‑1 phát triển, 14.179 sketch, 17.100 photo, Kaggle T4. Nền và nhánh như kế hoạch. Chỉ chẩn đoán có nhãn. U dùng nhiều sketch ngoài nguồn, F dùng ô phẳng của từng ảnh. Với hai đầu xếp hạng A, B tách từng thay đổi điểm trước chuẩn hóa theo lớp photo. Đặt M bằng phần trung bình lớp, W bằng phần dư. Chia tương tác đều nên đóng góp của M là một nửa tổng của AP(A+M)−AP(A) và AP(B)−AP(A+W). Dùng cùng evaluator. Đầu vào phản thực chia hai để tránh cắt ở giới hạn cosine. So với kết quả ban đầu, sai số AP tuyệt đối trung bình từng đầu dưới 1,51 × 10⁻⁷, cực đại 0,000127 do khác độ chính xác và thứ tự điểm gần hòa. Không dùng những thứ hạng phản thực cho mô hình.

| Phản thực | Δ mAP | M | W | M−W và CI 95% |
|---|---:|---:|---:|---:|
| fixed → U |+3,115|+1,089|+2,027|−0,938 [−2,626, 0,642]|
| U → F |−1,707|−1,597|−0,110|−1,487 [−2,625, −0,311]|

Phần M chiếm 62,15% phương sai thay đổi U → F. Với U → F, ảnh hưởng M âm rõ trên 25 lớp truy vấn, 5000 lần bootstrap seed 42, cố định tham chiếu. Chưa chứng minh riêng W gây hại, CI [−0,420, 0,243]. Với fixed → U, chưa xác định M hay W chi phối. Các lớp photo không đồng nhất về nội dung, không thể đồng nhất M với semantics hoặc W với nhiễu nền. Không dùng việc giảm sai số vector làm tiêu chí duy nhất cho phương pháp mới.

## Kiểm tra độ bền sau khi xem kết quả

[Mã CPU](../../../experiments/ext1_pair_replay/partition_robust_report.py) · [Bảng kiểm tra](partition_robust.txt)

Khi thay U bằng mốc ô phẳng F, áp dụng phần dịch trung bình lớp trước cho −1,678 [−2,578, −0,715], áp dụng sau cho −1,515 [−2,362, −0,589]. Mỗi thứ tự đều giảm ở 20/25 lớp. Tương phản M−W trung bình theo lớp là −1,500. Khi lần lượt loại một lớp truy vấn rồi tính lại theo số truy vấn, tương phản nằm từ −1,734 đến −1,213. Giữ gallery, đích U và các bảng hạng cố định. Đây là kiểm tra ảnh hưởng của lớp truy vấn, không phải huấn luyện hay đánh giá lại trên 25 split độc lập.

Với fixed → U, phần W tăng khi áp dụng trước ở 24/25 lớp và khi áp dụng sau ở cả 25 lớp. Mức tăng lần lượt là 1,938 [1,383, 2,529] và 2,116 [1,543, 2,728]. W thay đổi vị trí các photo so với photo lớp khác dù trung bình trong mỗi lớp không đổi. Đây vẫn là truy hồi theo lớp, không đo nhận dạng instance.
