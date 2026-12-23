# Dịch chuyển chung và thông tin riêng của từng truy vấn

[Bài toán](gain-protocol.md) xuất phát từ việc bỏ đi một thành phần dọc hướng cố định B làm giảm mAP của sketch ở [thử nghiệm 18](affine-results.md). Cần phân biệt ba việc khác nhau, gồm hướng cố định trong mạng, vector thay đổi ở đầu ra và mức thay đổi thứ hạng theo từng truy vấn. Đây là phân tích sau chấm, không thử thêm phương pháp.

## Các cặp gồm hai ảnh sai

Với cùng hai photo sai cùng lớp, tính mức thay đổi chênh lệch cosine của hai photo trước và sau can thiệp ở sketch. Tách trung bình trên 24 lớp truy vấn hợp lệ và phần lệch riêng mỗi lớp. Nhân hai ước lượng từ hai nửa nguồn tách biệt để đo mức lặp lại. Dùng 62.261 cặp đã ghép theo chuẩn vector trước chuẩn hóa và lượng cạnh. Mỗi nửa có 50 nguồn khác nhau mỗi lớp. Cột E và thay đổi H tính theo đơn vị $10^{-6}$.

| Thay đổi ở sketch | Δ mAP | E chung | E riêng theo lớp | Tỷ phần E riêng | Thay đổi H [95% đồng thời] |
|---|---:|---:|---:|---:|---:|
| Trả phần dọc B vào U | +0,416 | 75,92 | 3,39 | 4,27% | −1,60 [−3,84, +0,63] |
| Trả Z vào phép đọc đều | +5,355 | 1.334,26 | 108,38 | 7,51% | −56,23 [−74,09, −40,39] |
| Trả Z khi giữ cách đọc gốc | +7,127 | 927,71 | 115,58 | 11,08% | −95,86 [−118,84, −74,89] |
| Chỉ thêm hằng số B | −3,582 | 663,83 | 40,83 | 5,79% | +4,55 [−9,29, +18,67] |

[Bảng năng lượng](gain.csv) · [Mười hai khoảng Bonferroni](gain-intervals.csv). Bootstrap 50.000 lần theo lớp photo. Hai hàng đầu dùng U ở photo, hai hàng sau dùng photo gốc. U là thông điệp đọc đều, bằng tổng hằng số B và phần Z phụ thuộc trạng thái ảnh. H đo mức lệch theo lớp giữa thứ tự khi truy vấn bằng sketch và bằng photo nguồn. Cả hai mức tăng trên 5 điểm đều bắt đầu từ đối chứng bị tắt Z. Không dùng làm mức cải thiện so với fixed-prefix. Hàng đầu đo một phía khi bên photo cố định ở U, khác tác động trung bình của hai thứ tự đổi miền ở thử nghiệm 18.

Ở cả bốn hàng, E riêng khác 0 và thấp hơn E chung trong các khoảng đồng thời. Ngay cả khi cộng **cùng hằng số** B cho mọi sketch trước đầu đọc, E riêng vẫn là 40,83 [32,79, 49,66]. Đầu đọc phi tuyến và chuẩn hóa đầu ra có thể biến một điều chỉnh chung thành nhiều phản ứng khác nhau. Vì thế kết quả thử nghiệm 18 chưa phân biệt được tác dụng của mức chung với ích lợi của sự biến thiên hệ số riêng từng ảnh.

Hai photo sai đổi chỗ cho nhau không trực tiếp đổi AP. Tỷ phần năng lượng trong bảng không phải tỷ phần mAP lấy lại được. Cần kiểm tra thêm các cặp mà một hàng gallery liên quan và hàng kia không liên quan đến truy vấn.

## Các cặp gồm một ảnh đúng và một ảnh sai

Xét từng cặp i và j khác lớp. Khi sketch thuộc lớp i, thứ tự j trước i là một lỗi. Khi sketch thuộc lớp j, thứ tự i trước j lại là lỗi. Nếu có những lỗi được sửa theo **cả hai chiều**, không mức cộng cố định nào cho i và j giải thích được mọi chuyển đổi đó. [Kế hoạch và công thức](flips-protocol.md) cho phép mỗi cặp tự chọn một hướng riêng, vì vậy cận thu được vẫn áp dụng cho mô hình chặt hơn chỉ gán một số cho từng photo.

Đếm chi phí từng cặp theo [phân rã AP](burden.md). Mỗi ảnh sai đứng trước ảnh đúng có chi phí $1/(Pr)$ với P là số photo đúng lớp và r là hạng photo đúng. Một cặp được sửa trả lại chi phí cũ, một lỗi phát sinh lấy đi chi phí mới. Cặp luôn sai cũng có thể đổi chi phí nếu hạng của ảnh đúng thay đổi.

| Chuyển đổi | Chi phí lấy lại | Chi phí mới | Phần cặp vẫn sai | Δ mAP |
|---|---:|---:|---:|---:|
| Trả phần dọc B vào U | 3,630 | 2,118 | −1,096 | +0,416 |
| Trả Z vào phép đọc đều | 17,655 | 7,741 | −4,559 | +5,355 |
| Trả Z khi giữ cách đọc gốc | 19,275 | 6,338 | −5,810 | +7,127 |
| Chỉ thêm hằng số B | 5,296 | 13,344 | +4,466 | −3,582 |

[Chi tiết chi phí](flips-costs.csv). Δ mAP bằng cột chi phí lấy lại trừ chi phí mới rồi cộng cột phần cặp vẫn sai. Đơn vị là điểm AP trung bình. Tất cả chỉ số gallery đều được giữ nguyên. Tổng chi phí của các cặp đổi thứ tự có hòa điểm ở ít nhất một lượt chấm dưới 0,00008 điểm trong mỗi phép đo. Các cặp đó được tính theo thứ tự của evaluator cho bảng AP và bỏ khỏi hai tỷ lệ sau.

| Chuyển đổi | Cận cho sửa đúng (%) | Khi bỏ từng lớp khỏi tổng (%) | Cận cho mọi lần đảo (%) | Khi bỏ từng lớp khỏi tổng (%) |
|---|---:|---:|---:|---:|
| Trả phần dọc B vào U | 0,416 | 0,396 – 0,433 | 0,808 | 0,769 – 0,852 |
| Trả Z vào phép đọc đều | 0,620 | 0,575 – 0,683 | 2,184 | 2,075 – 2,288 |
| Trả Z khi giữ cách đọc gốc | 0,703 | 0,651 – 0,773 | 2,195 | 2,139 – 2,303 |
| Chỉ thêm hằng số B | 0,276 | 0,260 – 0,289 | 0,385 | 0,375 – 0,405 |

[Cận đầy đủ](flips.csv) · [100 phép bỏ một lớp khỏi tổng](flips-omit.csv). Mỗi phép bỏ lớp chỉ thay các cặp được tính khi tổng hợp, không thay gallery dùng cho AP. Đây là phân tích độ nhạy trên tập hữu hạn. Hai khoảng dao động không biểu thị mức tin cậy. Hàng đầu có cùng con số làm tròn 0,416 ở hai bảng do trùng hợp, một bên đo điểm mAP ròng và một bên đo phần trăm chi phí cặp sửa đúng.

## Giới hạn và quyết định

1. Thay đổi ở đầu ra không hoàn toàn giống nhau cho mọi truy vấn. Có đảo hạng đúng–sai theo hai chiều trên cùng cặp photo, kể cả khi chỉ cộng một vector cố định **trước** đầu đọc.
2. Cận cho các lần sửa đúng nhỏ hơn 0,71% ở cả bốn chuyển đổi. Chưa có chứng cứ cho thấy phần lớn AP tăng bắt buộc đến từ thông tin riêng từng truy vấn. Cũng chưa chứng minh có thể tái tạo phần còn lại bằng một mức cộng chung. Phép kiểm tra chỉ xét hướng đổi thứ tự, cho phép chọn hướng riêng từng cặp và chưa ràng buộc độ lớn hay các cặp không đảo.
3. Không dùng kết quả này để cộng điểm cho từng photo, trừ trung bình tập truy vấn hay cứu ứng viên 18. Phép phân biệt còn thiếu là một đối chứng biểu diễn độc lập với dữ liệu test, đo tác động của thông tin riêng từng ảnh khi kiểm soát cùng cường độ thay đổi và cùng nhánh xử lý.

[Kiểm tra trên hai T4 và tái lập](reproduce-gain.md) · [Bản kê](gain-sha256.txt)
