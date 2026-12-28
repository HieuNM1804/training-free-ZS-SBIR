# P474 · Phản xạ giữ hình học khôi phục được nhiều tên hơn

**Loại giả thuyết về ưu thế của ngắt đôi thật.** Mỗi truy vấn có 231 cơ hội. Trên sketch hạng DD sau 512 và trượt cả 22 lần đơn, đếm số lần có ít nhất một cặp đưa tên đúng vào top 32. Ma trận Gram của truy vấn, 22 lần đơn và 231 cặp được giữ với sai số tối đa 2,27×10⁻⁶. Đây là phép đo độ phủ có nhãn, không phải kết quả truy hồi.

|Đại lượng|Ext-1|Ext-2|
|---|---:|---:|
|Số sketch đủ điều kiện|94|130|
|Ngắt thật|48|48|
|Phản xạ qua không gian sinh bởi DD và các lần đơn|63|66|
|Quay phần trực giao|49|46|
|Quay khi giữ cả 32 hướng text dẫn đầu DD|38|45|
|Thật trừ phản xạ, điểm phần trăm, CI 95%|−15,96 [−27,63, −4,95]|−13,85 [−31,31, −0,98]|

Dù chỉ có trung bình 1.932 / 1.904 từ khác nhau lọt top 32 qua các lần phản xạ so với 2.636 / 2.613 của ngắt thật, phản xạ gặp tên lớp thường xuyên hơn. Có thể do bản thân các từ dễ lọt vào 32. Mỗi phép quay ngẫu nhiên dùng một mẫu trên mỗi sketch. CI ghép theo lớp 10.000 lượt, seed 42. Dùng P472, chạy `python -B run.py launch`, `python -B run.py check` rồi `python -B report.py`. [Số liệu](results.csv).
