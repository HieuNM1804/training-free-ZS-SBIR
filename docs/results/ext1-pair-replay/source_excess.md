# Lỗi lặp theo nguồn và hiệu quả tương đối của moment

[Kế hoạch](source_excess-plan.md) · [GPU](../../../experiments/ext1_pair_replay/source_excess.py) · [CPU](../../../experiments/ext1_pair_replay/source_excess_report.py) · [Dữ liệu](source_excess.npz) · [Kết quả](source_excess.txt)

Sketchy Ext‑1 phát triển. T4, nhánh `research/sketch-principal-transport` trên `e04f01ef40504c31c564b8cfdf6853175ac83488`. Giữ nguyên từng cặp lỗi ở [phân tích trước](reloss.md) và bản vẽ đối chứng cùng nguồn S. Thêm một bản vẽ C lấy đều từ các sketch khác nguồn cùng lớp trên mỗi cặp. Chỉ tính phần chi phí khi ảnh nguồn đúng, bản vẽ đối chứng sai ở cả ba cách đọc. Hai nhóm có giao nhau. Chi phí S khớp lượt trước với sai số tối đa dưới 5,64 × 10⁻⁸ từng truy vấn. Ước lượng trung bình hai seed với 5.000 bootstrap lớp ghép cặp, seed 42.

| Chi phí và mức giảm, theo điểm AP | S | C | S trừ C [95%] |
|---|---:|---:|---:|
| Tổng căn có dấu g |6,200|4,431|1,769 [1,293, 2,225]|
| Moment A |5,633|4,006|1,626 [1,181, 2,056]|
| Chênh g trừ A |0,567|0,425|0,143 [0,094, 0,197]|

**Kiểm tra đã khóa đạt.** Phần lặp vượt đối chứng C giảm 0,140 và 0,145 điểm ở hai lần lấy mẫu. Khi chỉ đếm lỗi có photo đúng khác ảnh nguồn, hiệu là 0,143 [0,094, 0,197]. Dùng từng cách đọc a, g, A để đánh giá bản vẽ đối chứng vẫn cho hiệu dương. Không cộng các số này vào mAP.

**Kiểm tra bổ sung sau khi xem kết quả.** Nếu S và C cùng giảm một tỷ lệ, tương tác tính theo điểm vẫn dương vì chi phí S ban đầu cao hơn. Tỷ lệ giảm 9,150% với S và 9,581% với C, chênh −0,431 điểm phần trăm [−1,690, 0,716]. Hiệu dương ở 13/25 lớp. Loại phần giao, hiệu −0,669 [−2,759, 1,245]. Áp tỷ lệ giảm của C cho lượng lỗi ban đầu của S trong từng lớp, phần dư thực đo −0,035 điểm AP [−0,101, 0,027]. Chưa có bằng chứng cho tác dụng chọn lọc theo nguồn. Đây là lý do dừng trước MVP. Chưa xác định vai trò của nền, tư thế hoặc nét vẽ.
