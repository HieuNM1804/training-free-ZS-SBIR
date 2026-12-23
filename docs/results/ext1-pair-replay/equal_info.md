# Ép cùng độ tập trung làm giảm mAP và có thể tăng khả năng tìm đúng nguồn

18/12/2026 · Ext‑1 phát triển · research/equal-semantic-information trên e04f01ef · T4. [Lý do kiểm tra](information_state-plan.md) · [Đối chứng](../../../experiments/ext1_pair_replay/information_state.py) · [Dữ liệu](information_state.npz) · [CPU](../../../experiments/ext1_pair_replay/information_state_report.py) · [Kết quả](information_state.txt)

[Kế hoạch MVP](equal_info-plan.md) · [GPU](../../../experiments/ext1_pair_replay/equal_info.py) · [Dữ liệu](equal_info.npz) · [CPU](../../../experiments/ext1_pair_replay/equal_info_report.py) · [Kết quả và từng lớp](equal_info.txt)

**Loại.** Đạt 75,544 mAP và 76,227 P@100. Chênh so với tích cũ +0,876 [−2,315, 4,828] mAP, dương ở 5/25 lớp. So với biểu diễn tốt nhất 78,014, giảm 2,470 [1,250, 3,670] điểm. Không thử giá trị thông tin khác hoặc bổ sung thành phần sửa điểm.

## Giả thuyết và phép kiểm

Trên 5.287 cặp photo có trọng số trong [thử nghiệm trao đổi độ tin cậy](refine_swap.md), tổng B = Σ p²/μ dự báo đúng bên có xác suất đầu cao hơn trong 83,02% [76,78, 88,65] cặp. Ở đây p là phân bố một ảnh trên 33.121 tên, μ là prior công khai của [hệ 78,014](refine_measure.md). B là hệ số trùng của một ảnh với chính nó trước khi nhân hằng số chung. Phần lớn chênh lệch giữa các cặp có thể hoàn toàn hợp lệ. Cần kiểm tra trực tiếp liệu đặt cùng mức B có giúp retrieval.

| Phân vị B | 10% | 50% | 90% |
|---|---:|---:|---:|
|Sketch|12,81|122,15|645,41|
|Photo|80,46|412,28|1.120,89|

Thay toàn bộ đầu đọc bằng điểm trên họ phân bố mũ có $B=601$. Chọn mức này theo lượng thông tin khi biết một tên trong 601 lựa chọn đồng khả năng. Đây là giả định, chưa có bằng chứng rằng mọi ảnh cần đúng mức này. Giải phương trình trên từng ảnh, không dùng ảnh tham chiếu hoặc hạng để chọn nghiệm. Phép chia đôi đặt phân kỳ chi bình phương cố định có tiền lệ trong [Chopin và cộng sự, ICML 2024](https://arxiv.org/pdf/2310.11914#page=7). Liên hệ [positive-pair kernel](https://arxiv.org/pdf/2210.01883#page=19) và [CLIP](https://proceedings.mlr.press/v139/radford21a.html) như kế hoạch.

Trên toàn bộ 31.279 ảnh, sai số tương đối lớn nhất của B dưới 6 × 10⁻¹⁰, sai số chuẩn vector tối đa dưới 2 × 10⁻⁷. Nhân tử logit trung vị 1,674 ở sketch và 1,092 ở photo, cực đại 64,79 và 34,84. Những nghiệm lớn là dấu hiệu một số ảnh cần khuếch đại chênh rất nhỏ để đạt mức định trước. Cận mAP khi giải hòa bất lợi và có lợi lần lượt 75,54397 và 75,54447.

## Hai nhiệm vụ có phản ứng khác nhau

| Biểu diễn | mAP | P@100 | Ảnh nguồn thắng trong 99 đối thủ cùng lớp |
|---|---:|---:|---:|
| z |78,014|80,176|54,923%|
| Chỉ chuẩn L2 |74,252|75,231|55,809%|
| Đặt B bằng nhau |75,544|76,227|56,177%|

Tỷ lệ thắng ảnh nguồn tăng 1,254 điểm phần trăm [0,469, 2,151] so với z. So với chuẩn L2, tăng 0,367 [−0,296, 1,054], đồng thời mAP tăng 1,292 [−0,228, 3,007]. Do cả hai CI chứa 0, không quy được lợi ích riêng cho phép thay phân bố thay vì thay chuẩn.

Để so hai đích công bằng, kiểm tra hậu nghiệm với cùng trọng số mỗi ảnh nguồn cho cả hai chỉ số. Chênh mAP vẫn −2,390 [−3,594, −1,162]. 16/25 lớp có AP giảm nhưng khả năng chọn đúng nguồn tăng. Ví dụ snail có −6,44 mAP và +7,58 điểm phần trăm chọn nguồn. Kết quả giới hạn ở can thiệp này. Chưa chứng minh sự đánh đổi là bắt buộc cho mọi biểu diễn.

Bootstrap ghép trên 25 lớp, 5.000 lần seed 42. Đo mAP chính theo truy vấn trên đủ 17.100 ảnh, giữ trùng. Chỉ số nguồn cho mỗi nguồn trọng số như nhau, tính hòa là nửa. Các phép thử trên cùng tập phát triển không thay thế đánh giá độc lập.
