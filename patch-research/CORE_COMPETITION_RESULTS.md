# Giữ đúng tên trong từ điển vẫn có thể làm mAP@200 giảm

[Giao thức 13cc2e03](CORE_COMPETITION_PROTOCOL.md) · [Mã b4117b23](patchstudy/core_competition.py) · [Ánh xạ chỉ dùng hậu kiểm](patchstudy/label_ids_eval.py) · [Ext-1](patchstudy/core_competition_1.json) · [Ext-2](patchstudy/core_competition_2.json)

**Dừng cắt cứng từ điển.** Trong các lớp có token tên chính xác thuộc C, giới hạn vào C làm tăng 3,91 [2,65, 5,57] điểm trên Ext-1 nhưng giảm 3,00 [0,27, 5,93] trên Ext-2. Trong các lớp có token tên nằm ngoài C, mức giảm là 15,79 / 14,33. Nhóm này chỉ có 3 / 2 lớp, gồm windmill ở cả hai tập. Sự hiện diện của một tên chưa giải thích đủ khác biệt. Đặc biệt, các lớp scissors, wheelchair và tree đổi dấu dù cùng tên trong C ở cả hai split.

| Điểm | Ext-1 mAP / P@100 / trắng / hạng đầu | Ext-2 mAP / P@200 / trắng / hạng đầu |
|---|---|---|
| FP | 69,16 / 76,85 / 3,51 / 38,05 | 64,69 / 61,53 / 2,60 / 21,01 |
| U + V, P376 | 76,44 / 82,22 / 7,03 / 74,09 | 75,32 / 73,29 / 5,29 / 38,08 |
| U, cắt phần ngoài C | 72,35 / 79,62 / 8,88 / 94,11 | 68,35 / 65,62 / 8,67 / 69,09 |
| (U + V) / b | 67,21 / 70,58 / 5,86 / 56,57 | 65,63 / 64,16 / 2,92 / 23,02 |
| U / b, chỉ dùng C | 78,02 / 79,99 / 7,82 / 79,70 | 71,24 / 69,93 / 6,23 / 49,49 |
| V, phần ngoài C | 70,02 / 74,62 / 6,40 / 63,00 | 71,64 / 69,40 / 4,87 / 34,88 |
| V / (1 − b) | 70,40 / 76,00 / 7,00 / 74,22 | 72,27 / 70,06 / 5,07 / 37,09 |
| Chọn P376 hoặc C bằng AP thật | 80,63 / 82,85 / 6,88 / 70,90 | 78,88 / 76,68 / 3,59 / 29,13 |

U và V là phần khớp ở 1.363 từ chung và 31.512 từ còn lại, b là khối lượng C của photo. Chọn bằng AP thật là cận hậu kiểm khi chỉ chọn một trong hai thứ hạng theo truy vấn. Không dùng để nhận kết quả. Trắng tính trong 200 kết quả, hạng ảnh đúng đầu tiên tính từ 1.

## Tác động phụ thuộc thứ tự

| Tên lớp theo evaluator | Số lớp | Cắt V trước | Tiếp theo chia b | Chia b trước | Tổng thay đổi |
|---|---:|---:|---:|---:|---:|
| Ext-1 trong C | 20 | −0,35 | +4,26 | −10,58 | +3,91 |
| Ext-1 ngoài C | 3 | −33,02 | +17,23 | −1,76 | −15,79 |
| Ext-1 thiếu token | 2 | −1,94 | +3,87 | −5,63 | +1,93 |
| Ext-2 trong C | 16 | −1,11 | −1,89 | −13,90 | −3,00 |
| Ext-2 ngoài C | 2 | −32,91 | +18,57 | +1,62 | −14,33 |
| Ext-2 thiếu token | 3 | −24,48 | +21,00 | +7,93 | −3,49 |

Trên toàn bộ mỗi split, trung bình hai thứ tự cho phần cắt V là +3,36 / −0,68 và phần đổi mẫu số là −1,78 / −3,40. Chia b khi giữ V có thể đẩy các photo ít chứng cứ trong C lên rất cao. Không xác nhận chia cho b là nguyên nhân tăng điểm độc lập.

## Có nhận ra trường hợp thiếu tên từ đầu vào?

Mốc khối lượng C theo số chiều là 4,15%. Ở nhóm tên trong và ngoài C, tỷ lệ photo vượt mốc lần lượt 69,8% và 30,7% trên Ext-1, 69,6% và 7,5% trên Ext-2. Khi bỏ xác suất chính token tên khỏi cả tử và mẫu của phép đo sau chấm, hai tỷ lệ Ext-1 thành 33,8% và 35,7%. Chênh giữa hai nhóm ở sketch ban đầu nhỏ hơn so với photo. Xét hai phía cùng trên hoặc cùng dưới mốc, chênh lệch cặp đúng so cặp sai +2,35 [−6,10, 10,03] / +3,59 [−5,65, 12,02] điểm phần trăm. Chưa có bằng chứng đủ mạnh để ra quyết định theo ngưỡng.

Tái lập qua training-free.ipynb, A100, sử dụng [tập C cố định](VOCABULARY_CROSS_RESULTS.md). Chỉ đọc tệp ID lớp khi đã chấm xong. CI ghép lớp 95%, seed 42, 10.000 lần. Dùng double. Chia thêm cho khối lượng C của sketch đổi 5.158 / 13.340 vị trí do làm tròn trên toàn bộ xếp hạng, các chỉ số tổng hợp giữ nguyên. Đổi batch ảnh hoặc sketch ở mức embedding cho sai lệch dưới 4e−15. Cùng dùng hai split phát triển, chưa mở TU-Berlin.
