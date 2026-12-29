# P866 · Đối chiếu S01 trong review

Chấm lại thống kê từ kết quả toàn tập [P241](../P241/README.md), [P243](../P243/README.md), [P253](../P253/README.md), cùng β=90, dot, drawing ở sketch, photo of the ở photo. Kiểm tra trùng tên, số lượng, AP trực tiếp CLIP từng lớp. Ghép lớp 10.000 lượt seed 42, giữ trọng số số sketch. [Dữ liệu ghép](matched.csv) · [Tách lớp theo tên trùng chính xác](coverage.csv).

|Hiệu ứng Route hai phía so CLS gốc|Ext‑1 @all|Ext‑2 @200|
|---|---:|---:|
|601 tên|−0,555|−4,091|
|20.931 tên|+1,489|+0,182|
|32.875 token|+2,157|+0,587|
|Tương tác 32.875 trừ 601|+2,712 [1,196, 4,347]|+4,678 [1,517, 8,200]|

Đây là chênh lệch hai hiệu ứng. Trên Ext‑2 chỉ số dương lớn chủ yếu vì Route mất 4,091 điểm với 601 tên. Lợi ích riêng Route trên 32.875 chưa loại 0 ở Ext‑2. Không suy ra ảnh hưởng của kích thước từ điển. Ngân hàng khác cả nguồn, số từ, độ dài và độ phủ. Route vừa thay query vừa loại CLS khỏi khóa và giá trị, giữ đường residual và MLP.

Ext‑1, ở lớp có tên trong 601, 32.875 so 601 với CLS chênh −6,28. Ở lớp thiếu tên chênh +15,43. Trung bình −0,21 không chứng minh hai bộ tương đương. Trong riêng nhóm có tên, tương tác vẫn dương +3,17 [1,47, 4,98] và +4,89 [1,06, 9,03]. Đây là phân tầng hậu kiểm. Không đưa nhãn vào bộ đọc. [P867](../P867/plan.md) cô lập hai can thiệp trên mẫu và kiểm tra độ nhạy với câu photo.
