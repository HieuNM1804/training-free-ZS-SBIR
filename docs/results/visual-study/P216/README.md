# P216 · Hai cách đếm đối thủ đổi gần cùng tập cặp photo

P208 cho điểm gần nhau dù lý do thay trọng số có thể khác. Kiểm tra lại trên 14.179 sketch Ext-1 cho thấy hai cách đếm đối thủ có độ trùng 91,86% trên các bộ ba đổi hạng. Chưa biết có cần hai thứ tự đầu vào. Phép thử tiếp theo là so với một dãy cố định sinh từ một thứ tự duy nhất.

Giữ sketch và mốc Best202. OnlyP dùng số đối thủ khác nhau xếp trên token trong ít nhất một thứ tự, RanksP chỉ dùng giá trị lớn hơn của hai số lượng. ProfileP gán dãy độ lớn của OnlyP theo thứ tự của Best202. Tính Jaccard trên các tập thay đổi so với mốc. Mỗi quan sát gắn với truy vấn, giữ nguyên mọi ID trùng. Gồm cả sửa và hỏng theo thứ tự KD. Cột cuối đo ảnh đúng vào hoặc ra top 200.

| So với OnlyP | Cặp đổi chung / hợp | Jaccard cặp, % [CI95] | Jaccard thành viên, % [CI95] |
|---|---:|---:|---:|
|RanksP|5.045.264.686 / 5.492.513.550|91,86 [90,92 đến 92,84]|87,83 [85,73 đến 89,64]|
|ProfileP|4.874.304.967 / 6.163.641.463|79,08 [76,76 đến 81,19]|62,39 [54,56 đến 70,24]|

Cả ba dự đoán trong [kế hoạch](plan.md) qua ngưỡng. Ở ProfileP, chênh giữa hai cột là 16,69 điểm [8,25 đến 24,90], dương ở 20/25 lớp. Hai cột có đơn vị đếm khác nhau nên chưa chứng minh nguyên nhân theo độ sâu. So với OnlyP, ProfileP có ít nhất 3.052.896.727 và nhiều nhất 3.380.618.103 bộ ba cùng sửa theo các số đếm đã lưu. Tỷ lệ giao trên hợp không phải phần điểm AP giải thích được.

Từ các khoảng cách Hamming, phần giao I bằng nửa tổng hai khoảng cách tới mốc trừ nửa khoảng cách giữa hai can thiệp. Số cùng sửa t bị chặn trên bởi số sửa nhỏ hơn và I, chặn dưới bởi 0 và I trừ số hỏng nhỏ hơn. Siết thêm bằng số dương vốn trong top 200 nếu có. Lấy cận riêng từng sketch rồi cộng. Bootstrap lớp ghép 10.000 lượt seed 42. Chạy check.py từ gốc ở máy có P208. Đã kiểm mọi bảng đến sáu quan sát, khớp 2.957 bộ ràng buộc và tái lập [kết quả](decision.json). Chỉ hậu kiểm dữ liệu đã xem.
