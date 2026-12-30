# P1020 · Một trong hai nhóm patch có nhận diện vật thể tốt hơn?

Mẫu phát triển P930 gồm 1.000 và 840 sketch, giữ đủ gallery. Chỉ xét các cặp hai nhánh tách từ đầu bất đồng nghiêm ngặt và chênh log điểm P376 trên 0,05. Chọn nhánh có tỉ lệ vector khác nhau sau conv1 lớn hơn, bỏ phiếu trắng nếu hòa. Trong mỗi ô truy vấn và khoảng biên của P1018, lấy trung bình độ chính xác của hai nhóm P376 đúng và sai với trọng số cặp như P1018. Trọng số ô bằng trung bình điều hòa tổng hai khối lượng. Các cách tách có thể tạo tập bất đồng khác nhau.

|Độ chính xác cân bằng (%)| Ext-1 | Ext-2 |
|---|---:|---:|
|Đa dạng, chia xen kẽ|51,40 [47,47, 55,28]|50,51 [45,81, 55,74]|
|Đa dạng, chia ngẫu nhiên|49,71|51,20|
|Chọn nhóm đông hơn|49,52|47,97|
|Chọn entropy từ thấp hơn|45,60|49,07|

Loại theo [đăng ký](plan.md). Trọng lượng lỗi được phủ 4,417 / 3,291 không phải mức tăng AP. Chênh lệch so với chia ngẫu nhiên +1,69 [−2,77, 6,18] / −0,68 [−8,19, 7,52]. Chưa có căn cứ để chọn nhóm theo độ đa dạng. Không khái quát sang cách chia khác. Không triển khai trộn điểm. [Số liệu](effects1020.csv). Chạy p1020.py rồi report1020.py sau P1018b, kiểm SHA và tái hiện mọi AP. Bootstrap ghép lớp 10.000 lần seed 42. T4 mất 235,86 / 154,75 giây.
