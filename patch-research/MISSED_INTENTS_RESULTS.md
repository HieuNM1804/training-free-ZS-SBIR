# Lý do không nên tiếp tục tối ưu một ID chỉ bằng mAP

[Giao thức 33f6dbfe](MISSED_INTENTS_PROTOCOL.md) · [Mã 40bf407f](patchstudy/missed_intents.py) · [Ext-1](patchstudy/missed_intents_1.json) · [Ext-2](patchstudy/missed_intents_2.json)

**Ngay cả khi giữ nguyên cả hai vector 256 chiều, tỷ lệ sketch không có ảnh đúng trong top 200 đã cao hơn FP 7,78 [5,29, 10,95] và 8,43 [4,89, 12,25] điểm phần trăm.** Nén hai đầu sau đó chỉ làm tăng thêm 2,60 và 0,71 điểm phần trăm với CLS gốc. Cần xử lý hiện tượng xếp rất nhiều ảnh cùng một nghĩa sai trước khi đầu tư thêm vào dung lượng mã. Kết quả chưa xác định nguyên nhân duy nhất của lỗi qua từ.

| Phương pháp | Ext-1 mAP@all | Ext-1 trắng top 200 (%) | Ext-2 mAP@200 | Ext-2 trắng top 200 (%) |
|---|---:|---:|---:|---:|
| CLIP gốc | 30,16 | 5,09 | 36,18 | 2,61 |
| FP | 69,16 | 3,51 | 64,69 | 2,60 |
| P376 | 76,44 | 7,03 | 75,32 | 5,29 |
| QG có gộp 200 lân cận | 84,05 | 13,10 | 77,65 | 16,16 |
| CLS gốc, 256 từ, giữ cả hai | 80,43 | 11,29 | 75,27 | 11,03 |
| CLS gốc, chỉ nén photo | 79,24 | 12,00 | 73,96 | 12,06 |
| CLS gốc, chỉ nén sketch | 79,45 | 14,06 | 74,41 | 11,18 |
| CLS gốc, nén cả hai, tương quan | 79,63 | 13,89 | 74,18 | 11,74 |
| CLS gốc, nén cả hai, đường chéo | 78,49 | 15,94 | 74,49 | 16,11 |
| Q, giữ cả hai | 81,31 | 10,47 | 76,37 | 9,42 |
| Q, chỉ nén photo | 80,31 | 10,91 | 75,18 | 10,94 |
| Q, chỉ nén sketch | 79,55 | 12,89 | 75,67 | 11,30 |
| Q, nén cả hai, tương quan | 79,98 | 13,10 | 75,05 | 12,31 |
| Q, hai ID với tách trung vị | 79,94 | 13,72 | 75,55 | 14,36 |

Với CLS gốc và mã theo tương quan, riêng nén sketch đóng góp +2,33 [1,09, 4,03] và −0,09 [−1,74, 1,33] điểm phần trăm vào tỷ lệ trắng. Phần photo +0,27 [−0,37, 0,87] và +0,80 [−0,29, 1,89]. Các hiệu ứng là trung bình hai thứ tự nén. Từ hai ID chuyển về FP cứu được 1.514 / 1.242 lượt nhưng làm hỏng 43 / 82 lượt khác theo tiêu chí có ít nhất một ảnh đúng. So với QG và FP, 1.399 / 1.800 sketch trắng với QG có ảnh đúng với FP. Hai phép đánh giá phụ thuộc cùng gallery và cùng sketch.

## Các ý nghĩa dự phòng

Lấy 200/k vị trí đầu, làm tròn xuống, trên từng bảng của k ID theo tương quan cao nhất với CLS gốc. Không dùng nhãn để chọn. Bảng có thể trùng ảnh, không lấp thêm, không nhập lại thành thứ hạng. Đây là phép đo độ phủ, không phải mAP của một phương pháp.

| Số ID | Số vị trí mỗi ID | Ext-1 trắng (%) | Ext-2 trắng (%) |
|---|---:|---:|---:|
| 1 | 200 | 13,89 | 11,74 |
| 2 | 100 | 11,50 | 10,56 |
| 4 | 50 | 8,56 | 8,74 |
| 8 | 25 | 6,45 | 6,32 |
| 16 | 12 | 4,08 | 3,27 |

Với 16 × 12 vị trí, 1.441 / 1.080 sketch trắng được cứu và mất thêm 50 / 5 lượt. Kết quả cho thấy lựa chọn thay thế có thông tin. Chưa xác định liệu một quy tắc xếp hạng thống nhất giữ được mAP hay có thể vượt các đối chứng đa dạng hóa đã biết. Một kiểm tra cần thiết tiếp theo là tách tác động của nhiều hướng diễn giải với tác động đơn thuần của việc thêm ảnh ngẫu nhiên vào danh sách. Đo cả số ảnh đúng và hạng ảnh đúng đầu tiên cùng mAP.

## Tái lập và đánh giá

Nhánh research/sketch-missed-intents, A100-SXM4-40GB qua training-free.ipynb. [Chuẩn bị như trước](ADDRESS_METRIC_RESULTS.md), chạy missed_intents.py. Đánh giá trên 14.179 và 12.694 sketch. Một thứ tự hòa seed 42, vì vậy các chữ số cuối khác trung bình năm lượt báo cáo trước. Nhãn chỉ dùng chấm. Khoảng bootstrap lớp 95% ghép, 10.000 lần seed 42, chưa hiệu chỉnh nhiều lần thử. Hai split Sketchy đã dùng phát triển, chưa đo TU-Berlin. metrics gồm AP@all, AP@200, P@100, P@200, tỷ lệ trắng top 10, 50, 100, 200, trung bình số nhóm trong 200 vị trí và số ảnh đúng trung bình. misses xen kẽ phép hợp 200 vị trí mỗi bảng và phép hợp giới hạn 200/k. Tên both_better và both_worse đếm lượt chuyển từ trắng sang có ảnh đúng và ngược lại so với dùng một ID.
