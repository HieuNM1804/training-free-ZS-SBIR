# Biết cận của các tên bị cắt chưa đủ để ước lượng điểm truy hồi

[Giao thức 8aa372a9](CENSORED_NAMES_PROTOCOL.md) · [Cận 18371bde](patchstudy/censored_names.py) · [Chấm 92e97bb0](patchstudy/censored_grade.py) · [Ext-1](patchstudy/censored_grade_1.json) · [Ext-2](patchstudy/censored_grade_2.json)

**Loại phép trung điểm log.** Khi biết 16 ID photo và xác suất gốc của chúng, log điểm có khoảng khả dĩ quá rộng và lệch. Với cùng 16 tên, phương pháp kém phép bù đều 1,01 [0,21, 1,87] / 0,70 [−0,17, 1,54] điểm. Chênh so FP +4,969 [2,39, 7,61] / +10,409 [6,26, 14,80]. So với P376 −2,31 [−3,58, −1,24] / −0,22 [−0,93, 0,56]. Ext-1 thiếu 0,031 điểm cho mục tiêu +5. Lý do dừng chính là hiệu quả trước các đối chứng.

## Khoảng điểm

Đặt L,U là hai đầu khoảng theo [giả định simplex](CENSORED_NAMES_PROTOCOL.md). Tất cả cặp có điểm P376 nằm trong khoảng khi dùng trọng số double. Độ rộng trong bảng là trung bình nhân U/L. Vị trí là trung bình của log(K/L) chia log(U/L), trong đó K là tích vô hướng thật của P376. Cột phía trên là tỷ lệ K lớn hơn căn của LU. Các nhóm chỉ tính sau chấm.

| Nhóm | Ext-1 độ rộng / vị trí / phía trên | Ext-2 độ rộng / vị trí / phía trên |
|---|---|---|
| Tất cả cặp |487,72 / 0,361 / 10,34%|393,79 / 0,366 / 12,02%|
| 200 photo đầu theo P376 |1,62 / 0,200 / 1,98%|2,09 / 0,200 / 1,96%|
| Photo cùng lớp |5,52 / 0,259 / 6,49%|7,24 / 0,262 / 7,05%|

Độ lệch ở 200 photo đầu có thể do chọn nhóm bằng K. Không dùng tỷ lệ quan sát để chọn điểm khác bên trong khoảng. Giả định xác suất còn lại có thể phân bố tùy ý miễn không vượt xác suất thứ 16 bỏ qua ràng buộc cùng sinh ra từ vector CLIP và cùng từ điển.

## Xếp hạng

| Điểm | Ext-1 mAP@all / P@100 / trắng / hạng đầu | Ext-2 mAP@200 / P@200 / trắng / hạng đầu |
|---|---|---|
| FP |69,16 / 76,85 / 3,51 / 38,05|64,69 / 61,53 / 2,60 / 21,01|
| P376 |76,44 / 82,22 / 7,03 / 74,09|75,32 / 73,29 / 5,29 / 38,08|
| Chỉ 16 tên |74,13 / 82,54 / 7,12 / 73,86|75,86 / 73,55 / 5,18 / 36,85|
| Chuẩn hóa lại 16 tên |75,76 / 80,61 / 6,45 / 65,01|73,85 / 72,71 / 4,82 / 33,96|
| Bù đều |75,14 / 82,52 / 7,10 / 70,61|75,81 / 73,58 / 5,14 / 36,83|
| Cận dưới L |74,14 / 82,54 / 7,12 / 73,89|75,86 / 73,55 / 5,17 / 36,85|
| Cận trên U |47,11 / 70,40 / 11,37 / 134,45|62,70 / 53,64 / 6,84 / 41,25|
| Trung điểm cộng |56,63 / 76,11 / 9,22 / 108,45|69,12 / 62,35 / 5,84 / 35,80|
| Trung điểm log |74,13 / 82,31 / 7,13 / 78,19|75,10 / 72,93 / 5,39 / 37,60|
| Trung điểm log lưu 64 byte |74,13 / 82,31 / 7,13 / 78,20|75,10 / 72,93 / 5,39 / 37,60|
| Trung điểm log bỏ giới hạn thứ 16 |75,16 / 82,19 / 7,15 / 74,23|75,68 / 73,46 / 5,21 / 37,56|
| Hai bản, trung điểm log |75,51 / 84,07 / 5,94 / 60,75|77,84 / 75,72 / 4,77 / 34,30|
| Hai bản, P376 đủ từ |77,86 / 84,11 / 5,92 / 59,32|78,10 / 76,07 / 4,88 / 34,87|

Trắng là phần trăm truy vấn có 0 ảnh đúng trong 200 kết quả đầu, hạng đầu lấy trung bình. 64 byte là phần lưu theo photo, gồm 16 ID 16 bit và 16 xác suất fp16. Không photo nào cần điều chỉnh tổng do lượng tử hóa. Không gán bảo đảm cận double cho bản 64 byte.

## Kiểm tra

A100 qua training-free.ipynb, dùng [đầu vào](DUAL_LOOKUP_RESULTS.md), PYTHONPATH trỏ vào ab_src, chạy `python -Bu ../patchstudy/censored_grade.py > censored_grade.log`. Trên 1.196 trường hợp giả lập, so phép tính bằng tổng tích lũy có trừ các vị trí đã biết với tính trực tiếp sau loại trừ, sai số dưới 2,8e−17. Thay đổi photo và sketch cùng lô từ đặc trưng cho sai khác dưới 1,3e−15, chưa lặp từ pixel. [KD-SBIR](ab_src/tf_sbir/metrics.py) trên [thứ hạng đơn điệu](patchstudy/ranking_depth.py) với 6 tiến trình cho trung điểm log double, 64 byte, bù đều, P376, hai bản với trung điểm log và P376. Lệch dưới 0,000022 điểm mỗi truy vấn. Đối chứng khác dùng cùng phép tính theo hạng. Seed 42, CI bootstrap ghép lớp 10.000 lần, không hiệu chỉnh đa kiểm định. Giữ mọi bản trùng, không dùng TU-Berlin.
