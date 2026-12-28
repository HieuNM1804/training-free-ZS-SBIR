# P451 · Tác dụng của softmax phụ thuộc vào độ khó

Giữ nguyên posterior của mọi photo và thay posterior của sketch bằng logit để đo trên cùng thứ tự dot trực tiếp. Kiểm tra riêng phép chấm KD gốc trên DD khớp từng AP P376, đồng nhất thức Gibbs sai tối đa 4,22×10⁻¹⁵ sau chuẩn hóa trong double. Điểm hai cột cuối là đo chẩn đoán. CI 95% bootstrap ghép lớp, 10.000 lần, seed 42.

|Đại lượng|Ext-1 @all|Ext-2 @200|
|---|---:|---:|
|Nhóm P449|855|897|
|AP nhóm này, DD → logit|8,06 → 10,22|7,44 → 11,31|
|Chênh|+2,16 [1,55, 2,84]|+3,87 [1,45, 7,91]|
|AUC thắng lớp sai P442, DD → logit|25,06 → 32,18|33,79 → 40,22|
|Mẫu 40 mỗi lớp P350|1.000|840|
|AP mẫu, DD → logit|76,42 → 68,79|74,51 → 73,30|
|Chênh|−7,63 [−10,22, −5,22]|−1,21 [−4,62, 1,79]|
|Lợi / hại quy về toàn mẫu|+1,00 / −8,63|+3,84 / −5,05|
|Cho biết đáp án để chọn đầu đọc tốt hơn từng ca|77,42|78,35|

Phân tích bổ sung theo truy vấn cho thấy ngay cả khi biết chọn chính xác giữa hai đầu đọc thì trần trên mẫu vẫn dưới 80. Tên đúng hạng 1 đến 32 có 638/652 sketch bị giảm AP trên Ext-1. Ở Ext-2 có 205/415 bị giảm, 73 tăng, 137 hòa. Loại bỏ phương án thay softmax bằng logit. Nhóm khó đã được chọn theo lỗi DD nên có lợi thế cho phép thay thế. Không quy kết nhân quả cho độ khó hay gán phần tăng này cho phương pháp mới. Thay softmax giữ thứ tự từ, không đưa tên từ dưới 512 vào top 32.

Chạy launch.py và fetch.py sau P449 với cache P376 rồi report.py và query.py. [Kế hoạch](plan.md) · [Số đo](results.csv) · [Hậu kiểm](query.csv).
