# Hạng nhì trong 49 patch của mỗi sketch

ViT-B/32 đóng băng, patch sau block 11 chiếu bằng FP, chỉ mục photo FP giữ nguyên. Hạng theo AP dùng nhãn sau chấm trên toàn gallery. Hạng theo attention lấy trung bình 12 head của đầu đọc FP. Mỗi dòng chỉ dùng một patch trừ dòng FP.

| Lựa chọn | Ext-1 mAP@all | Ext-2 mAP@200 |
|---|---:|---:|
|FP|69,16|64,69|
|Hạng nhất theo AP|83,16|85,97|
|Hạng nhì theo AP, giữ đồng hạng|77,40|79,86|
|Mức AP cao thứ hai phân biệt|77,40|79,14|
|Hạng nhì theo attention|58,29|55,56|

Hạng nhì được kiểm tra bằng hai phép tính độc lập trên cùng ma trận AP. Sắp xếp rồi lấy phần tử thứ hai cho kết quả trùng với bỏ một cực đại rồi lấy cực đại còn lại. Ext-2 có 3.332 sketch đồng hạng nhất. Khi bỏ mọi ô đồng hạng nhất, ba sketch không còn mức AP thấp hơn nên mẫu còn 12.691.

[Bảng điểm](patch_second.csv) · [Đối chiếu và bootstrap theo lớp](patch_second_paired.csv)
