# Các cách đọc CLIP có gặp khó ở cùng bản vẽ không?

22/12/2026 · Chỉ phân tích điểm từng truy vấn đã lưu của Sketchy Ext‑1 phát triển · `research/attention-displacement` trên `4922e206` · [Kế hoạch](role_signaltransfer-plan.md) · [Mã](../../../experiments/ext1_pair_replay/role_signaltransfer_report.py) · [Kết quả](role_signaltransfer.txt).

**B1, R và z cùng xếp một bản vẽ cao hơn bản còn lại trong 76,35% so sánh đã cân theo nguồn và lớp**, CI95 [74,01, 78,54]. Điều này xảy ra dù B1 và z dùng từ điển, còn R chỉ đọc các patch thị giác. Cả ba dùng chung backbone, ảnh và tiêu chí lớp. Mức đồng thuận không xác định nguyên nhân hoặc tính độc lập giữa các biểu diễn.

## Thiết kế

Dùng cặp sketch vẽ cùng ảnh nguồn. Mỗi sketch đã được mã hóa và truy hồi độc lập trên đủ 17.100 photo. Chỉ ghép sau khi có AP. Xét mọi cặp trong mỗi nguồn rồi tập con cùng số ô có patch lặp nội dung. Không bỏ bản trùng trong gallery. Gọi ρ là tỷ phần năng lượng của value tại đầu đọc cuối biến thiên theo vị trí, bằng tổng bình phương các độ lệch so với trung bình qua patch chia tổng bình phương value. Định hướng chênh AP từ bản có ρ cao trừ bản có ρ thấp. Cân đều các cặp trong nguồn, nguồn trong lớp và 25 lớp. Bootstrap cụm lớp ghép 5.000 lần seed 42, gallery cố định.

| Cách đọc | Mọi cặp, 35.852 | Cùng số ô lặp, 2.193 [CI95] | Khi ρ và tập trung attention ngược chiều, 1.039 [CI95] |
|---|---:|---:|---:|
| B1 |+7,139|+9,526 [7,241, 12,361]|+3,358 [1,038, 5,750]|
| W₀ |+5,040|+6,228 [4,380, 8,237]|+1,232 [−0,266, 2,863]|
| Fixed-prefix zero-data |+7,015|+9,663 [7,452, 12,153]|+2,583 [0,570, 4,759]|
| R |+6,673|+8,990 [6,867, 11,310]|+2,684 [0,748, 4,762]|
| U, cùng tập từ với z và tiên nghiệm đều |+6,692|+8,452 [6,422, 10,716]|+2,602 [0,859, 4,435]|
| z |+5,974|+7,441 [5,480, 9,565]|+2,038 [0,421, 3,776]|

Trong 2.193 cặp của 1.390 nguồn, B1, R và z cùng ưu tiên bên ρ cao trong 48,54% và cùng ưu tiên bên ρ thấp trong 27,81% theo trọng số. Nếu hoán vị riêng AP của mỗi đầu đọc trong mỗi nguồn, kỳ vọng ba dấu bằng nhau là 25% khi không có hòa. Đây là mốc ngẫu nhiên hóa có điều kiện. Mức 76,35% là đồng thuận giữa ba đầu đọc, không phải tỷ lệ dự báo đúng của ρ. Mẫu tất cả cặp cho 74,74%.

Khi ρ cao ở phía có attention ít tập trung hơn, chênh còn dương ở R và z. Tuy nhiên, [ép tỷ phần này về 1/2](role_readspread.md) cho cả hai bên khiến chênh AP của R tăng từ 8,990 lên 9,249, của z từ 7,441 lên 7,672. ρ dự báo được một phần độ khó nhưng thay đổi lượng năng lượng này chưa sửa được lỗi. Nhóm cùng số patch lặp vẫn khác nhau về nội dung, độ chi tiết, người vẽ và cách bố trí. Không suy ra đặc điểm hình học nào là nguyên nhân.

[So sánh trong miền và khác miền](role_domainswap.md) phân biệt phần đã hiện diện khi chỉ so với sketch khác và phần tăng thêm khi so với photo.
