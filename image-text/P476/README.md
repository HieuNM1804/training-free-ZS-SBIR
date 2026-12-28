# P476 · Phần nằm trong không gian của 22 lần ngắt đơn

**Loại.** Khớp góc giữa hướng thay thế và DD với góc của mỗi cặp thật. Trên 83/94 và 105/130 ca ghép theo tên và hạng, đo xác suất trúng ít nhất một lần trừ cùng xác suất ở sketch khác lớp. Đơn vị điểm phần trăm. Đây là độ phủ chẩn đoán qua 231 cơ hội.

|Lợi thế riêng|Ext-1|Ext-2|
|---|---:|---:|
|Trong không gian DD và ngắt đơn|12,76|5,43|
|Phần trực giao|−0,36|0,74|
|Trong trừ ngoài, CI 95%|13,12 [0,36, 28,42]|4,69 [−5,59, 12,47]|
|Trong trừ hướng cộng ghép góc|−4,32 [−14,62, 7,16]|−5,03 [−11,65, 0,26]|

Chưa đủ căn cứ theo đuổi ngắt đôi. Phép chiếu và ghép góc vẫn dùng đầu ra cặp. Không suy ra chỉ đọc các lần ngắt đơn là tương đương. Số lần trúng của cặp và cộng khớp P472, sai số cosine và trực giao dưới 7×10⁻⁷. Bootstrap theo lớp đích seed 42, 10.000 lượt. Dùng P472, chạy `python -B run.py launch`, `python -B run.py check`, `python -B report.py`. [Số liệu](matched.csv).
