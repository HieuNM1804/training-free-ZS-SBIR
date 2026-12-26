# P231 · Điểm cosine và thứ hạng sau khi tắt β ở sketch

Sketchy Ext-1, 14.179 truy vấn, 17.100 photo kể cả trùng. Mỗi dòng giữ nguyên photo và tắt β cuối ở sketch, trừ dòng ProfileP chỉ đổi phía photo. Các mốc đã biết. Đây là [hậu kiểm](plan.md), không chấm mô hình mới.

|Phép đổi|Δ mAP|Δ biên cân [CI95]|Lớp giảm biên|Δ xác suất thắng (điểm %)|Lớp tăng thắng|
|---|---:|---:|---:|---:|---:|
|Best202-SketchOn|+5.484|-0.01703 [-0.03185, -0.00158]|18|+2.652|24|
|DD01-DD11|+9.112|-0.04395 [-0.07772, -0.00953]|16|+4.158|25|
|DP01-DP11|+7.997|-0.02540 [-0.05136, 0.00271]|15|+3.694|23|
|NativeQOff-CLIP|+8.759|+0.01457 [0.00758, 0.02232]|4|+5.074|22|
|PD01-PD11|+10.264|-0.01544 [-0.04513, 0.01629]|18|+4.386|25|
|PL-BothL|+7.997|-0.02540 [-0.05136, 0.00271]|15|+3.694|23|
|PP01-PP11|+9.874|-0.03302 [-0.06291, -0.00206]|17|+4.225|25|
|ProfileP-Best202|+1.002|+0.07778 [0.06436, 0.09296]|0|+0.856|21|
|TextQOff-TextNative|+5.939|-0.04065 [-0.05308, -0.02771]|22|+3.646|18|

H1 đạt. H2 chỉ đúng cho Route trong hai điều kiện. PL và DP01 lặp cùng một hàng. H3 trượt vì trong bốn cặp tiền tố, chỉ PP vượt cả hai tiêu chí về biên. H4 đạt, nhưng ProfileP được chọn sau khi xem P208.

Đặt M(c,d) là cosine trung bình giữa sketch lớp c và photo lớp d. Với π là tỷ lệ photo, lấy trung bình [M(c,c)+M(d,d)−M(c,d)−M(d,c)]/2 khi c,d độc lập theo π và khác nhau. Đây chính là trung bình biên đúng trừ sai theo lớp có trọng số πc(1−πc), vì hai hạng theo c,d đối xứng khi lấy kỳ vọng. Các số hạng cộng riêng theo photo hoặc sketch biến mất trong trung bình toàn tập. Quy mô theo từng hàng vẫn có thể đổi. Chỉ áp dụng đẳng thức này cho biên, không áp dụng cho mAP, bootstrap hay tỷ lệ thắng. Không dùng trọng số này để truy hồi.

Bootstrap ghép lớp 10.000 lượt seed 42 trên gallery cố định. Kết quả bỏ từng nhóm sketch, số cặp sửa/hỏng và ảnh đúng vào/ra 200 nằm trong [bảng chi tiết](decision.json). Chạy check.py từ thư mục chứa ket-qua.
