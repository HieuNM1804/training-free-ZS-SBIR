# P206 · Thứ tự token và độ nhạy của sketch đối với khoảng cách điểm

Trên Sketchy Ext-1, dùng một phép hoán vị tọa độ kèm đổi dấu chung cho hai ma trận text, giữ nguyên tích vô hướng giữa các token. Lấy dãy điểm từ phép biến đổi đó và gán lại theo thứ tự token thật của từng ảnh. Đây là can thiệp chẩn đoán. Nó thay cả độ lớn và hình dạng dãy điểm.

|Giữ thứ tự thật trên cả hai phía|mAP toàn bộ 14.179 sketch|
|---|---:|
|Giữ cả hai dãy điểm (Best202)|76,763|
|Thay ở photo (QProfile)|75,640|
|Thay ở sketch (PProfile)|52,119|
|Thay ở cả hai (RealOrder)|61,376|

Giữ dãy điểm thật nhưng dùng thứ tự từ đối chứng cả hai phía đạt 22,323. Cosine thị giác cùng cách đọc đạt 67,661.

## Kiểm tra dự đoán trên 9.459 sketch thuộc 17 lớp

Đã xem 3.300 sketch trước khi [khóa dự đoán](direction-check.md). Bỏ toàn bộ tám lớp đầu khỏi kiểm định này. Bootstrap ghép theo lớp 10.000 lần, seed 42.

|Hiệu mAP|Trung bình|CI 95%|Số lớp dương|
|---|---:|---:|---:|
|Best202 − PProfile|23,995|17,126 đến 31,128|17/17|
|Best202 − QProfile|1,113|0,428 đến 1,807|13/17|
|QProfile − PProfile|22,882|16,081 đến 29,953|17/17|
|Best202 + RealOrder − QProfile − PProfile|6,293|0,825 đến 12,352|12/17|

Hiệu ứng của dãy điểm phụ thuộc phía can thiệp và dãy điểm ở phía còn lại. Chưa tách được miền, tiền tố text, cách đọc và vai trò truy vấn. Chưa có bằng chứng tương ứng về phân biệt ảnh nguồn trong lớp. Các lớp này từng dùng khi phát triển. Không tính chênh lệch với đối chứng phá liên kết là mức tăng phương pháp. Xem [kết quả](direction-check.json) và [kế hoạch gốc](plan.md).

## Kiểm định gốc

Cả hai kiểm định ở [kế hoạch](plan.md) đạt yêu cầu. Các đối chứng hoán vị kèm dấu giữ hình học giữa các token nhưng còn có thể mang thông tin thị giác. Kết quả không tách riêng ngữ nghĩa ngôn ngữ. Cần kiểm tra liệu mức ưu tiên cố định cho photo có đủ để giải thích các thay đổi.

|Hiệu trên Ext-1|ΔmAP [CI95]|Lớp tăng|Cặp sửa|Cặp hỏng|Vào 200|Ra 200|
|---|---|---:|---:|---:|---:|---:|
|Best202-CLIP|46.602 [40.801, 52.541]|25|28682825438|3489507937|1678132|619056|
|Best202-Psham|6.410 [4.031, 8.849]|23|4491410653|3268415964|1022330|958815|
|Best202-VisualCross|9.102 [6.368, 12.009]|23|5403161789|3256535114|1038356|901256|
|Best202-RealProfile|54.440 [49.064, 59.789]|25|28660728314|2376923062|2037404|565195|
|RealOrder-RealProfile|39.053 [34.128, 44.317]|25|28314833545|7043485804|1759538|512229|
|Best202-PProfile|24.644 [19.085, 30.561]|25|13049073403|1654989220|1537337|1082284|
|Best202-QProfile|1.123 [0.538, 1.720]|19|2037513758|2450408518|817654|774226|

[Biên bản kiểm chứng](validation.json) · [Đối chiếu hai phiên](replay-check.json) · [Các lớp](classes.csv) · [Cặp](paired.json). Đã chấm lại toàn bộ khi mất kernel. 11.200 truy vấn còn từ phiên trước khớp ngoài thời gian. Với thứ tự ID chuẩn, chín hàng tham chiếu trùng P203 từng sketch. Phá hòa KD theo thứ tự gallery có thể khác khi xáo ID.
