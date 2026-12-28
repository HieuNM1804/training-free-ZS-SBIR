# P536 · Mỗi từ chọn thứ tự riêng cho 49 patch

Loại. Dùng chung từ điển 32.875, một lượt mã hóa sketch, đọc lại MLP cuối theo từng từ. Đối chiếu 40 sketch mỗi lớp, 1.000 / 840 sketch, toàn gallery DD, beta 90 và dot.

|mAP|Ext-1|Ext-2|
|---|---:|---:|
|DD|76,423|74,508|
|Biên từng từ so với tâm top 32|48,636|57,408|
|Điểm từng từ trực tiếp|67,651|71,663|
|Đóng băng MLP|28,982|36,927|
|Thứ tự mới, dãy xác suất DD|48,505|55,927|

Chênh chính −27,787 [−31,969, −23,399] / −17,100 [−26,629, −7,902]. Bootstrap ghép cặp 10.000 lượt theo lớp seed 42. Ở nhóm tên sau 512, P531 cho từ thật chọn cách đọc dùng chung và trúng 117/132, 141/160. P536 cho mỗi từ tự chọn, chỉ trúng 0/132 và 1/160. Chấm điểm trực tiếp trúng 4 và 5. Hai thiết kế khác cả cách chuẩn hóa giữa từ. Không thể quy toàn bộ cho thay đổi attention. Chạy run.py launch, run.py check, report.py sau P525. Xem scores.csv, deep.csv.