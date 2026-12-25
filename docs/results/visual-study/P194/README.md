# P194 · Hướng thay đổi qua key có lợi khi khớp góc nhưng gây thêm thất thoát ở top 200

M chỉ giữ cập nhật trung bình của MLP 11. K và V lần lượt phục hồi tính riêng từng patch trên đường chọn và đường truyền nội dung vào block 12. KV đi theo hướng K với góc của V quanh M, VK hoán đổi hai vai trò. [Khóa](plan.md) và [tiền lệ](sources.md).

|Ext‑1|mAP|Cận dưới|Cận trên|mAP@200|P@100|
|---|---:|---:|---:|---:|---:|
|CLIP|30.161|23.737|36.757|42.341|41.414|
|FP|69.159|63.843|74.402|77.421|76.854|
|Qproj|70.186|64.873|75.324|78.325|77.768|
|P01|70.326|64.957|75.523|78.678|78.137|
|Psham|70.353|65.030|75.544|78.495|77.925|
|M|64.136|58.001|70.276|75.768|75.155|
|KV|68.829|63.273|74.297|78.638|78.113|
|K|68.273|62.627|73.865|78.219|77.680|
|V|65.499|59.799|71.097|75.546|74.968|
|VK|65.210|59.324|71.015|75.856|75.246|
|Ksk|66.149|60.292|71.976|77.417|76.845|
|Vsk|65.664|59.786|71.464|76.606|76.019|
|Kph|66.402|60.425|72.321|76.633|76.070|
|Vph|63.457|57.297|69.557|74.207|73.593|

Hai so sánh K−VK và KV−V tăng 3,063 [1,833, 4,477] và 3,330 [1,621, 5,156] điểm. H1, H3 đạt. So với M, hướng K giảm số cặp mới sai trung bình 24.319 và 34.623 mỗi sketch. Tỷ lệ sửa có trọng số trên mẫu lỗi chung CLIP, FP tăng 7,34 và 12,80 điểm. H2 trượt vì thêm 2,82 và 2,51 ảnh đúng rời top 200 dù thêm 8,15 và 9,07 ảnh đúng vào. H4 trượt vì khi giữ phía kia ở M, chênh lệch tự nhiên phía sketch là +0,485 [−0,465, 1,428] và photo là +2,944 [1,260, 4,643]. [Số liệu](decision.json).

Phép kiểm tra bổ sung [sides.py](interaction.json) đo trực tiếp hiệu photo trừ hiệu sketch, +2,459 [0,218, 4,680]. Ở nhóm khó P183 là +0,954 [−0,317, 2,142]. Không khẳng định do nền. KV kém Psham 1,524 [0,549, 2,501] điểm, tăng 6/25 lớp, sửa 2.364.660.368 và làm hỏng 2.793.308.929 cặp, đưa 503.808 lượt ảnh đúng vào và 508.787 ra khỏi top 200. Chỉ là chẩn đoán.

Kaggle offline 2 T4, 14.179 sketch đơn, 17.100 photo, CI95 ghép 25 lớp 10.000 lần seed 42. Đã đối chiếu 142 đoạn với hai tệp đầy đủ, P115 và M K V của P192. Sau căn ID điểm trùng tuyệt đối. Khi tráo gallery có 24 lệch số học ở phân rã AP tối đa 2,23e−16, không đổi top 100/200/512. Chưa đạt khớp tuyệt đối mọi chỉ số. Chạy launch, smoke, launch --start, pull --watch, finish rồi sides từ thư mục làm việc có dữ liệu đánh giá.