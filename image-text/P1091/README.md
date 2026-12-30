# P1091 | AP của một từ đúng khi sketch xếp từ ấy rất thấp

Hậu kiểm có nhãn trên toàn bộ hai tập. Giữ photo F49 drawing theo P301, thay sketch ở nhóm đã chỉ định bằng vector one-hot tại tên lớp thật. Tên phải ánh xạ được trong từ điển. Các sketch khác giữ nguyên P376. Không dùng nhãn để suy luận. Xem [CSV](summary.csv) và [kế hoạch](plan.md).

|Nhóm hạng N49 > 32|Ext‑1|Ext‑2|
|---|---:|---:|
|Số sketch|3.887|4.451|
|P376 trong nhóm|38,77|47,14|
|Dùng đúng tên trong nhóm|97,48|98,35|
|mAP toàn tập nếu biết cả nhóm và tên đúng|92,54|93,28|
|Chỉ thay nhóm trượt cả 35 cấu hình và có tên sau 32, mAP toàn tập|87,42|85,28|

AP một từ chỉ phụ thuộc vào lớp và gallery. Các sketch cùng lớp không phải các lần đo độc lập về chất lượng từ. Bootstrap lớp 10.000 lượt, seed 42. Phép đo cho thấy khả năng phân biệt lớp trong photo khi đã biết tọa độ cần đọc. Không chứng minh có thể suy ra tọa độ từ sketch hay toàn bộ sai lệch do image encoder. Chạy audit.py --v114 <V114/full1> cùng dữ liệu P1090.
