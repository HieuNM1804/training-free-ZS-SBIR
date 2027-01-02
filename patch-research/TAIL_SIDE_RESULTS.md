# Tên nổi bật của sketch mang phần lớn lợi ích ở những photo đúng có FP thấp

[Giao thức d43dbc2a](TAIL_SIDE_PROTOCOL.md) · [Mã 49e31170](patchstudy/tail_side.py) · [Ext-1](patchstudy/tail_side_1.json) · [Ext-2](patchstudy/tail_side_2.json)

Sau [phát hiện phụ thuộc độ sâu](TAIL_IDENTITY_RESULTS.md), lần này cố định từng photo đúng của mỗi sketch. Nhóm đầu là 100 ảnh đúng có điểm FP cao nhất, nhóm sau là toàn bộ ảnh đúng còn lại. Việc chọn nhóm diễn ra trong đánh giá sau chấm. Ở nhóm sau, **khôi phục từ đứng trong 16 vị trí đầu sketch nhưng ngoài 16 vị trí đầu photo có đóng góp lớn hơn khôi phục những từ cả hai phía xếp thấp 1,48 [0,81, 2,30] / 1,38 [0,82, 1,98] điểm precision.**

## Định nghĩa

P376 có điểm q·p. Giữ 16 xác suất cao nhất của photo, san đều phần còn lại thành p₀, lấy E=q·p₀. Chia chênh lệch q·(p−p₀) theo hai tập từ. A dùng từ trong top 16 của sketch, B dùng phần còn lại. Tại mọi vị trí trong 16 từ đầu của photo chênh lệch bằng 0. Báo trung bình hai thứ tự thêm A và B vào E, nên tổng đóng góp chính xác bằng thay đổi dù chỉ số phi tuyến. Không dùng ngưỡng FP lúc truy hồi.

| Đóng góp tại hạng các photo đúng | Ext-1 và CI 95% | Ext-2 và CI 95% |
|---|---:|---:|
| A ở 100 photo FP cao nhất |−0,04 [−0,17, 0,08]|+0,002 [−0,31, 0,31]|
| B ở 100 photo FP cao nhất |+0,12 [−0,11, 0,37]|+0,04 [−0,29, 0,37]|
| A ở photo còn lại |+1,49 [0,88, 2,22]|+1,37 [0,70, 2,07]|
| B ở photo còn lại |+0,02 [−0,28, 0,31]|−0,01 [−0,43, 0,44]|
| Chênh sau trừ đầu của A |+1,53 [0,94, 2,24]|+1,37 [0,92, 1,84]|
| Chênh sau trừ đầu của B |−0,10 [−0,26, 0,03]|−0,05 [−0,31, 0,19]|
| Chênh sau trừ đầu của A, bỏ lớp chung khi thống kê |+1,58 [0,90, 2,39]|+1,38 [0,86, 1,94]|
| Chênh sau trừ đầu của A, trừ thêm nhóm ngẫu nhiên |+1,53 [0,94, 2,23]|+1,36 [0,92, 1,83]|
| Chênh sau trừ đầu của A, hai bản sketch |+1,56 [0,93, 2,31]|+1,33 [0,86, 1,82]|

Ở nhóm sau, thay đổi log điểm do A và B đều dương trung bình (+0,114 và +0,105 ở Ext-1, +0,124 và +0,135 ở Ext-2). B làm tăng log điểm một số ảnh đúng nhưng không tăng precision tương ứng. Trên toàn bộ truy vấn, đóng góp A vào mAP@all là +1,27 [0,74, 1,89] / +1,11 [0,52, 1,74], vào mAP@200 là −0,25 [−0,36, −0,16] / −0,30 [−0,50, −0,12]. Lợi thế ở nhóm sau chưa bảo đảm lợi ích đầu bảng. Nhóm FP cao khác 100 ảnh đầu thay đổi theo từng phương pháp trong lượt trước.

## Chỉ số chính

| Điểm | Ext-1 mAP@all / P@100 / trắng / hạng đầu | Ext-2 mAP@200 / P@200 / trắng / hạng đầu |
|---|---|---|
| FP |69,16 / 76,85 / 3,51 / 38,05|64,69 / 61,53 / 2,60 / 21,01|
| P376 |76,44 / 82,22 / 7,03 / 74,09|75,32 / 73,29 / 5,29 / 38,08|
| E |75,14 / 82,52 / 7,10 / 70,61|75,81 / 73,58 / 5,14 / 36,83|
| E+A |76,59 / 82,32 / 7,03 / 72,40|75,51 / 73,44 / 5,21 / 37,25|
| E+B |75,36 / 82,44 / 7,05 / 73,40|75,63 / 73,46 / 5,19 / 37,92|
| Hai bản, đủ từ |77,86 / 84,11 / 5,92 / 59,32|78,10 / 76,07 / 4,88 / 34,87|
| Hai bản, E |76,56 / 84,39 / 5,90 / 55,43|78,49 / 76,34 / 4,72 / 33,22|
| Hai bản, E+A |78,13 / 84,22 / 5,88 / 57,19|78,27 / 76,25 / 4,77 / 33,99|
| Hai bản, E+B |76,67 / 84,28 / 5,98 / 58,31|78,33 / 76,18 / 4,80 / 34,72|

Trắng là tỷ lệ phần trăm sketch không có ảnh đúng trong 200 vị trí đầu. Hạng đầu báo trung bình. Dùng 16 ID ngẫu nhiên cố định để thay tập A chỉ đạt 75,14 / 75,81, gần như E. Phép chọn ngẫu nhiên không giữ khối lượng q. Số lượng 16 xuất phát từ phép cắt đã có, chưa phải cơ chế mới. E+A cho thấy tiềm năng giữ thông tin ở những vị trí do ít nhất một phía đề xuất. Phiên bản phân tích vẫn dùng ma trận đặc, chưa chứng minh tiết kiệm chi phí.

## Tái lập

Trên A100 qua training-free.ipynb, cùng cache và môi trường [lượt trước](TAIL_IDENTITY_RESULTS.md), chạy `python -Bu ../patchstudy/tail_side.py > tail_side.log`. Chạy [KD-SBIR](ab_src/tf_sbir/metrics.py) với bốn tiến trình cho E, E+A, E+B, P376 ở độ sâu chuẩn, lệch cách tính theo hạng dưới 0,000020 điểm trên từng sketch. Các cấu hình khác dùng cùng quy tắc sắp hạng, giữ mọi bản trùng. Kiểm tra độc lập từ đặc trưng khi đảo, thêm, bớt, nhân bản hai phía lệch dưới 1,5e−15. Đẳng thức điểm và khôi phục chênh AP từ hai nhóm lệch dưới 4,6e−14. Chưa kiểm lại pixel. Bootstrap ghép lớp 10.000 lượt, seed 42, chưa hiệu chỉnh nhiều phép thử. Hai split đã dùng phát triển, không mở TU.

Trong JSON, A và B ở metrics lần lượt là E+A và E+B. Trong positive.all.effects và các nhóm tương ứng, thứ tự là precision do A, B, tổng, A ngẫu nhiên, B ngẫu nhiên, rồi log điểm do A, B, tổng. first và rest theo nhóm FP, gap là rest trừ first, net trừ tiếp chênh nhóm ngẫu nhiên. Các cột map theo mAP@all, mAP@200, P@100, P@200, trắng, hạng đầu, precision ở 100 ảnh đúng đầu và còn lại khi thứ tự thay đổi.
