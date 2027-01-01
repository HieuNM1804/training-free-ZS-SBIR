# Đổi riêng hướng của mã vị trí đủ gây suy giảm khi nội suy lưới

[Giao thức a5bdf882](POSITION_FACTORS_PROTOCOL.md) · [Mã a7b6ad8c](patchstudy/position_factors.py) · [Ext-1](patchstudy/position_factors_1.json) · [Ext-2](patchstudy/position_factors_2.json)

Giữ nguyên tất cả 49 patch của mỗi sketch. Dùng ViT-B/32, Q, B và từ điển cố định của P376. Mỗi ô bảng ghi mAP, P@K, phần trăm truy vấn trắng ở top 200 và hạng trung bình của photo đúng đầu tiên. K là 100 trên Ext-1 và 200 trên Ext-2. Hạng tính từ 1.

| Mã vị trí | Ext-1 @all | Ext-2 @200 |
|---|---|---|
| Gốc | 76,44 / 82,22 / 7,03 / 74,09 | 75,32 / 73,29 / 5,29 / 38,08 |
| Nội suy | 67,58 / 72,75 / 12,05 / 131,70 | 68,55 / 66,33 / 8,37 / 66,30 |
| Đổi Gram, giữ thừa số trực giao gốc | 75,61 / 81,42 / 7,60 / 81,43 | 74,20 / 72,24 / 6,33 / 46,00 |
| Đổi thừa số trực giao, giữ Gram gốc | 62,32 / 67,20 / 15,20 / 170,95 | 63,32 / 61,11 / 11,19 / 89,72 |
| Chỉ đổi chuẩn từng hàng | 75,99 / 81,89 / 7,31 / 78,77 | 74,62 / 72,67 / 5,85 / 41,80 |
| Chỉ đổi hướng từng hàng | 67,61 / 72,70 / 12,17 / 130,75 | 67,94 / 65,97 / 8,48 / 65,58 |

## Hai phép phân rã khác nhau

Lấy trung bình hai thứ tự thay đổi, bootstrap theo lớp 10.000 lần, seed 42. Đơn vị là điểm mAP. Mỗi cặp hàng cộng thành chênh lệch giữa nội suy và gốc trên cùng split.

| Thay đổi | Ext-1, CI 95% | Ext-2, CI 95% |
|---|---|---|
| Gram | +2,21 [1,78, 2,65] | +2,05 [1,25, 2,92] |
| Thừa số trực giao | −11,07 [−13,99, −8,35] | −8,83 [−11,33, −6,38] |
| Chuẩn từng hàng | −0,24 [−0,80, 0,25] | −0,05 [−0,74, 0,69] |
| Hướng từng hàng | −8,62 [−11,30, −6,15] | −6,73 [−8,86, −4,58] |

Có tương tác mạnh. Riêng trên nền mã gốc, đổi Gram làm giảm 0,83 / 1,12 điểm. Khi đã đổi thừa số trực giao, đổi Gram lại phục hồi được 5,26 / 5,22 điểm. Vì vậy mức dương trung bình của Gram không thể dùng làm bằng chứng rằng đổi Gram sẽ cải thiện P376. Bảo toàn toàn bộ tích vô hướng giữa các vị trí vẫn có thể làm giảm sâu độ chính xác. Dữ liệu phù hợp với vai trò của hướng mã đối với nội dung hoặc tham số đã học. Thiết kế này chưa phân biệt hai nguồn đó.

## Quyết định và kiểm tra

Dừng biến đổi mã vị trí. Giữ nguyên lưới và các vector đã học cho thí nghiệm ở ảnh gốc. Thí nghiệm hiện tại chỉ giải thích suy giảm khi đổi lưới. Ma trận sau nội suy có số điều kiện khoảng 14.536, cao hơn nhiều so với 85,74 của ma trận gốc. Tách bằng SVD double cho sai số Gram dưới 1e−10. Phép đổi hướng từng hàng không dùng nghịch đảo và cũng cho thấy mất điểm lớn.

Chạy bằng training-free.ipynb trên A100 với 10 worker sau [canvas](CANVAS_RESULTS.md), dùng cùng cache và thứ tự phá hòa. Bản a8a02cf5 chuẩn hóa nhầm trục ở trường mô tả cosine giữa các mã vị trí. Đã sửa trục kênh và thêm kiểm tra giá trị, chạy lại hai split từ ảnh. Toàn bộ bảng chỉ số retrieval khớp chính xác giữa hai lần. Cosine trung bình sau nội suy so với mã gốc là 0,824. Sai lệch cực đại khi tái tạo hai đầu mút trên batch đầu và khi đọc riêng một sketch đều dưới 1e−6. Các kiểm tra ở đây giới hạn ở đầu đọc sketch. Chưa dùng thí nghiệm chẩn đoán này để xác nhận phương pháp cuối.
