# Truy vấn photo chọn tên tốt hơn cả khi tìm trong sketch

22/12/2026 · `research/b1-paired-name-access` · Nền `4922e206` · Ext‑1 phát triển · [Kế hoạch](role_b1paired-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_b1paired.py) · [Đối chứng](../../../experiments/ext1_pair_replay/role_b1paired_fix.py) · [Kiểm thử](../../../experiments/ext1_pair_replay/check_role_paired.py) · [Phân tích](../../../experiments/ext1_pair_replay/role_b1paired_report.py) · [Bảng đầy đủ](role_b1paired.txt) · [Dữ liệu](role_b1paired.npz) · [Câu cố định](role_b1paired_fix.npz).

**Lợi thế của truy vấn photo tồn tại cả khi toàn bộ đối tượng đối chiếu là sketch của nguồn khác.** Khi giữ cố định miền đối chiếu, có thể thay loại ảnh truy vấn để đo lợi thế đó. Sau đó đổi miền đối chiếu và lặp lại. Cách này loại nguy cơ tính điểm trúng chính ảnh dùng để vẽ và cho phép đo phần phụ thuộc vào việc hai bên có cùng miền.

## Cùng vật thể, đổi cả hai phía

Đo sau trích xuất. Dùng đủ 14.179 sketch của 2.500 nguồn có cặp, 100 nguồn mỗi lớp. Mỗi lớp chia ngẫu nhiên thành hai nửa 50 nguồn. Từng nửa làm truy vấn cho nửa còn lại. Cùng cách chia với cả hai miền. Cân đều nguồn, cân đều bản vẽ trong nguồn. A là precision ở ngưỡng của từng ảnh đúng, lấy trung bình theo trọng số, tính chung các điểm hòa. Từng ảnh xử lý độc lập. Chỉ dùng liên kết nguồn, bản vẽ khác và nhãn sau khi mã hóa xong. Đây là **điểm A × 100 trên hai nửa tách biệt**. Các mAP chính thức dùng riêng toàn bộ 17.100 photo gồm ảnh trùng.

Mỗi ô ghi kết quả chọn một tên đứng đầu H và dùng phân bố đầy đủ D. S là sketch, P là photo. Chữ đầu là miền truy vấn. Ở B1, giữ cùng vai trò bên truy vấn và đối chiếu khi đổi ảnh. W₀ dùng câu phù hợp miền. Hai hàng sau dùng cùng câu ở hai bên, chỉ thay miền ảnh.

| Cách đọc | SS, H / D | SP, H / D | PS, H / D | PP, H / D |
|---|---:|---:|---:|---:|
| B1 |57,25 / 67,95|60,34 / 71,83|69,12 / 76,58|83,59 / 93,66|
| W₀ |62,11 / 68,79|63,46 / 76,87|74,44 / 77,35|86,99 / 90,77|
| W₀ câu bản vẽ |62,11 / 68,79|63,72 / 76,30|74,24 / 78,13|86,85 / 90,67|
| W₀ câu ảnh chụp |60,01 / 64,51|61,95 / 73,62|74,33 / 76,74|86,99 / 90,77|

## Lợi thế chọn tên tách được thành hai phần

Cho h là trung bình của PS−SS và PP−SP. Đặt d là nửa hiệu (PP−SP)−(PS−SS). Vậy PP−SP = h+d. h là lợi thế trung bình của loại ảnh truy vấn, d đo phần lợi thế thay đổi khi ghép đúng miền. Hệ số h lớn hơn |d| khi cả hai chênh bên trái bảng đều dương.

| Chỉ một tên, H | PS−SS [CI95] | PP−SP [CI95] | h | d |
|---|---:|---:|---:|---:|
| B1 |+11,87 [5,58, 17,35]|+23,25 [17,33, 29,59]|17,56|5,69|
| W₀ |+12,32 [6,51, 17,43]|+23,52 [18,07, 29,47]|17,92|5,60|
| Câu bản vẽ |+12,13 [5,97, 17,54]|+23,13 [17,69, 29,06]|17,63|5,50|
| Câu ảnh chụp |+14,32 [8,84, 19,40]|+25,04 [18,84, 31,57]|19,68|5,36|

Lợi thế của truy vấn photo trong việc [đưa một tên có ích lên sớm](role_b1atoms.md) lặp lại khi dùng diện tích thiếu hụt R theo toàn bộ 601 vị trí. Với B1, mức giảm R khi tìm trong sketch và trong photo lần lượt là 4,33 [2,00, 6,41] và 9,52 [7,21, 12,07]. Với W₀ là 5,03 [3,18, 6,82] và 9,57 [7,24, 12,38]. Tất cả chênh lệch chính cùng dấu khi chia lại bằng seed 43. CI95 theo lần chia seed 42, lấy lại 25 cụm lớp 5.000 lượt seed 42, cố định ảnh đối chiếu. Hai lần chia vẫn dùng cùng bộ dữ liệu.

Với phân bố đầy đủ, h của B1 giảm 2,33 [−2,03, 5,94], W₀ giảm 6,69 [4,60, 8,71] ở 24/25 lớp. Ở W₀, khoảng cách PP−SP thu hẹp một phần khi cho phép các tên sau tên đầu tham gia xếp hạng. Lợi thế truy vấn photo vẫn còn khi tìm trong sketch với phân bố đầy đủ, 8,63 [5,07, 12,23] ở B1 và 8,56 [3,09, 13,36] ở W₀.

**Hệ quả nghiên cứu.** Chỉ sửa thành phần đổi miền d sẽ bỏ sót phần h lớn. Kết quả tương thích với việc nét vẽ thiếu chi tiết cũng như với việc CLIP chưa truy cập tốt thông tin có sẵn trong nét. Nó chưa phân biệt được hai cách giải thích đó. [Đo qua từng bước cập nhật CLS](role_b1trace-plan.md) kiểm tra dự báo cụ thể hơn về mất tín hiệu ở block cuối. Các phép kiểm tra có hòa, số lượng bản vẽ khác nhau và tính AP trực tiếp khớp đến sai số dưới 10⁻¹² ở tensor nhỏ. Trên GPU, sai lệch giữa hai cách tính H dưới 3,4 × 10⁻¹⁶.
