# Thành phần chung làm đổi hạng, ô phẳng ước lượng sai hướng

Sketchy Ext‑1 phát triển. GPU Tesla T4 trên Kaggle offline, ViT‑B/32 cố định, seed 42, 5.000 bootstrap ghép cặp theo lớp truy vấn. Cùng nền `e04f01ef40504c31c564b8cfdf6853175ac83488`. Chẩn đoán tại `research/sketch-principal-transport`, MVP tại `research/sketch-flat-origin`. Các CI là theo từng so sánh trên tập phát triển và cố định các tham chiếu.

## Kết quả có thể dùng khi truy hồi

Mỗi sketch chỉ dùng 49 patch của chính nó. Trước khi đọc bằng từng head, trừ trung bình value trên các ô có biến thiên mức xám bằng 0 sau khi truyền ngữ cảnh. Photo gốc, cosine, không tham số. Cả 14.179 sketch đều có ô phẳng. Giữ đủ 17.100 ảnh.

**Loại MVP.** 70,567 mAP và 78,585 P@100. So với fixed-prefix zero-data 69,159, chênh +1,409 [−0,048, 2,817], 17/25 lớp dương. So với 69,389 lịch sử có dữ liệu seen, +1,178 [−1,835, 4,531]. So với moment bất đối xứng 71,183, −0,616 [−2,134, 1,003]. Trượt cả ngưỡng 71,39 và điều kiện ổn định. Không điều chỉnh biên độ.

[Kế hoạch và tiền lệ](flat_origin-plan.md) · [GPU](../../../experiments/ext1_pair_replay/flat_origin.py) · [Báo cáo CPU](../../../experiments/ext1_pair_replay/flat_origin_report.py) · [Dữ liệu](flat_origin.npz) · [Thống kê](flat_origin.txt)
## Các phép chẩn đoán dùng nhiều ảnh, có nhãn

[Ghép bốn nguồn](quartet.md) không thấy lợi thế chắc chắn của moment. Phép ghép bất biến với thiên lệch cộng cho mỗi photo, gợi ý kiểm tra lại trên cặp đảo hạng. Với mỗi ảnh đúng p đứng thứ r, là ảnh đúng thứ j, mỗi ảnh sai ở trên nó đóng góp 1/(r × số ảnh đúng) vào 1−AP. Trừ trung bình sketch từ 23 lớp ngoài cặp đang xét, khối lượng cặp sửa được đạt 12,728 điểm. Tính lại chi phí khi chỉ sửa các cặp này cho 6,272 điểm. Tính cả lỗi mới còn 3,270 [1,418, 5,074]. Cộng cùng hướng cho −8,037. **Đính chính** nhận định trong [kế hoạch](offset_ap-plan.md). Giữ thứ tự ảnh đúng cố định có thể tạo chu trình kể cả với 24 lớp. Đây là đại lượng chẩn đoán cặp, không phải mAP. Sai khác AP gốc từng query dưới 1,87 × 10⁻⁷. Với hòa giữ thứ tự cũ. Cột lỗi do hòa có trọng số tối đa 0,000072 trên một truy vấn.

[Mã GPU](../../../experiments/ext1_pair_replay/offset_ap.py) · [Mã CPU](../../../experiments/ext1_pair_replay/offset_ap_report.py) · [Dữ liệu](offset_ap.npz) · [Kết quả](offset_ap.txt)

Xếp lại toàn bộ gallery bằng evaluator gốc. Gọi S là trung bình vector sketch theo nguồn rồi theo lớp, giữ 25 lớp nhưng bỏ toàn bộ bản vẽ cùng ảnh nguồn với query. P là trung bình tương ứng của các photo nguồn. U là phần trung bình đều 49 patch, V là phần do attention chọn lọc. Trước khi lấy trung bình, cả hai chia cùng chuẩn thông điệp gốc để S = U + V. Trừ từng thành phần khỏi sketch. Loại toàn bộ lớp truy vấn cho S đạt 74,389, cao hơn bỏ nguồn 1,171 [1,057, 1,286], dương ở cả 25 lớp. Không dùng kết quả loại lớp làm mốc hiệu quả.
| Thành phần bị trừ trong chẩn đoán | mAP | Δ so với 69,159 | CI 95% |
|---|---:|---:|---:|
| S |73,218|4,059|2,350 đến 5,718|
| P |70,540|1,381|−0,135 đến 2,809|
| S−P |71,195|2,036|0,818 đến 3,252|
| U |72,274|3,115|1,761 đến 4,494|
| V |69,710|0,551|−0,590 đến 1,626|

Chia đều tương tác giữa U và V, đóng góp lần lượt 3,312 và 0,747 điểm. Chênh 2,565 [0,718, 4,353]. S vượt S−P 2,022 [0,529, 3,456]. Một phần có ích nằm ngoài hiệu trung bình giữa hai miền. Trung bình có thể chứa thông tin lớp, không kết luận đã tìm được trục phong cách thuần.

[Kế hoạch](refshift-plan.md) · [GPU](../../../experiments/ext1_pair_replay/refshift.py) · [CPU](../../../experiments/ext1_pair_replay/refshift_report.py) · [Dữ liệu](refshift.npz) · [Thống kê](refshift.txt)

## Vì sao MVP trượt?

Đo sai số bình phương khi dự đoán U ngoài nguồn, theo các hướng photo sau trừ tâm, chia năng lượng mục tiêu. Dùng ô phẳng nguyên bản đạt 0,393. Chỉ truyền qua ô phẳng và CLS cho 2,871, tệ hơn dự báo 0. Không chặn đường truyền qua nét. Sai số tái dựng descriptor gốc dưới 1,76 × 10⁻⁶. Không khẳng định mọi ô phẳng đều là giấy trắng.

[Kế hoạch](blank_path-plan.md) · [GPU](../../../experiments/ext1_pair_replay/blank_path.py) · [CPU](../../../experiments/ext1_pair_replay/blank_path_report.py) · [Dữ liệu](blank_path.npz) · [Thống kê](blank_path.txt)

Từ U ngoài nguồn thay bằng giá trị ô phẳng ngoài nguồn làm mất 1,400 [0,639, 2,097] điểm. Từ mốc ô phẳng này sang riêng lớp hiện tại ngoài nguồn mất 0,904 [0,536, 1,270]. Dùng chính ảnh hiện tại lấy lại 0,597 [0,416, 0,779]. Đây là phân rã tuần tự phụ thuộc thứ tự. Sai số lớn ngay khi dùng trung bình nhiều nguồn bác bỏ ý tưởng chỉ cần giảm nhiễu của ô phẳng. Cần kiểm tra phần không thay đổi theo vị trí trên mọi patch, kể cả patch có nét.
