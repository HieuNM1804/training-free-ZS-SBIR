# P1082 | Khớp cả biên từ và độ khó trước khi so sketch

Không đủ bằng chứng cho lợi thế của sketch khác sau hai điều kiện ghép. Đây là phép chẩn đoán hậu kiểm có nhãn, không sửa dự đoán.

Giữ cùng cặp của P1081 cho mọi hàng trên từng split. Mỗi cặp cần ít nhất một sketch khác nguồn cùng lớp có chênh AP P376 tối đa 5 điểm và có độ chênh cosine DD giữa hai từ dưới 0,001 giống sketch gốc. Mỗi sketch đóng góp một giá trị trung bình. So với tham chiếu không ghép điều kiện trên chính các cặp này.

| Nhóm | n | Tự chọn đúng | Cùng lớp | Cùng lớp đã ghép | Tự trừ đã ghép, CI theo lớp 95% |
|---|---:|---:|---:|---:|---:|
| Ext‑1 khó |108|54,24|69,82|53,65|+0,59 [−4,37, 4,87]|
| Ext‑2 khó |80|55,46|64,01|54,60|+0,86 [−3,13, 5,66]|
| Ext‑1 đủ điều kiện |925|61,51|64,72|61,79|−0,29 [−1,07, 0,43]|
| Ext‑2 đủ điều kiện |774|57,21|60,08|57,22|−0,01 [−0,79, 0,77]|

Không suy ra tương đương. Biên và AP đều là biến sau biểu diễn. Mẫu khó còn trung bình 9,60 / 16,59 cặp. CI theo cụm lớp 10.000 lượt seed 42. Dữ liệu, notebook và đường dẫn tái lập như P1081. Chạy collect.py trên cache P1066 trên Kaggle qua research.ipynb và audit.py trên dữ liệu đã lưu.
