# P227 · Tác động của β sketch trước và sau khi đọc qua text

Khảo sát hồi cứu Ext-1 trên 14.179 sketch, 17.100 photo gồm bản trùng. Có 35.852 cặp sketch từ 2.499 nguồn có nhiều bản vẽ. Một nguồn chỉ có một sketch nên không tạo cặp. Mọi liên kết nguồn và lớp chỉ dùng sau chấm. Không thay điểm hoặc tạo truy vấn từ hai sketch.

Đặt X, Y là điểm cosine khi tắt, bật β cuối ở sketch. Nếu Y = a(q)X + b(q)H + h(q), với H là ưu tiên cố định của photo, thì cùng hai hệ số a,b áp dụng được với hai bộ vector photo trước và sau khi bật β photo. H được phép thay theo biểu diễn photo và h có thể khác ở hai bộ. Đây là điều kiện cần để cùng một hướng dịch ở đầu ra phía sketch, kèm chuẩn hóa lại, giải thích cả hai bộ điểm. Với CLIP gốc, hướng đó là β nhân phép chiếu.

Lấy hai biên đúng trừ sai và nguồn trừ các ảnh cùng lớp còn lại trên mỗi bộ photo. Ghép thành bốn tọa độ, h triệt tiêu. Với hai sketch cùng nguồn, bốn hàng X1,Y1,X2,Y2 nằm trong không gian sinh bởi X1,X2,H. Nếu sai số từng ô ≤ ε thì sai số Frobenius ≤ 4ε. Do đó giá trị kỳ dị nhỏ nhất vượt 4ε bác mô hình ở dung sai này. Dung sai là giả định kiểm tra độ nhạy.

| Cách đọc | Số cặp bác bỏ ở 1e-5 | % ở 1e-6 | % ở 1e-5 [CI95] | % ở 1e-4 |
|---|---:|---:|---:|---:|
|CLIP|0|0.00|0.00 [0.00, 0.00]|0.00|
|CLS|35695|99.95|99.47 [99.33, 99.59]|95.38|
|Route|34728|99.56|96.61 [94.22, 98.22]|78.96|
|DP|34919|99.74|97.25 [95.43, 98.52]|82.10|
|DD|35147|99.79|98.00 [96.85, 98.87]|85.48|
|PP|35074|99.67|97.61 [95.35, 98.96]|85.52|
|PD|35033|99.77|97.51 [95.60, 98.69]|83.07|

Cân đều cặp trong nguồn, nguồn trong lớp và 25 lớp, bootstrap lớp B=10.000 seed 42. H1 và H2 đạt. Route dùng FP ở sketch và Route ở photo qua text, CLS dùng CLS qua text. Bốn tiền tố lấy từ [P210](../P210/README.md), các cấu hình khác từ [P207](../P207/README.md). Xem [khóa](plan.md) và [số liệu](decision.json). Chạy `python check.py` từ thư mục chứa ket-qua.

Đây là kết quả trên biên liên tục. Phi tuyến của softmax có thể đủ gây khác biệt. Chưa biết phần này có làm thay đổi thứ tự hay cải thiện AP. Không bác bỏ mô hình chỉ giải thích một bộ photo, hoặc mô hình có hệ số khác nhau cho từng bộ. Không phải bằng chứng có thuật toán mới.
