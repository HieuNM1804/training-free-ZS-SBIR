# Đổi vai giữa sketch và ảnh nguồn làm đảo thứ tự dự báo

**Điểm cần phân biệt.** Một sketch lặp lại được phần lớn thứ tự gây lỗi của sketch khác cùng lớp, nhưng mức đồng thuận là 0,757. Con số 0,975 từ [cận thứ tự](photo-response.md) cần nhãn và chi phí AP của 50 nguồn khác. Đổi miền đích làm đảo thứ tự giữa sketch và photo. Khoảng **66,35%** phần chênh lệch lặp lại trên các cặp ảnh sai phụ thuộc lớp truy vấn. Đây là bằng chứng về hành vi của biểu diễn, không phải phần trăm mAP mất đi.

## 1. Một sketch đơn so với ảnh nguồn

Đã khóa [giao thức từng truy vấn](individual-protocol.md) trước phép đo. Trên 62.261 cặp photo cùng lớp khớp về chuẩn và lượng cạnh, dùng các lớp truy vấn còn lại làm đối tác. Các photo trong cặp đều sai lớp với truy vấn đang xét. Dùng chênh lệch cosine của từng ảnh riêng để dự báo bên gây chi phí lớn hơn cho các sketch cùng lớp ở nửa nguồn kia. Lấy trung bình theo bản vẽ trong từng nguồn, sau đó theo lớp. Hoán đổi hai nửa. Không dùng bản vẽ khác để xử lý truy vấn.

| Dữ liệu dùng để dự báo | Theo độ lớn chi phí | Theo dấu | Phần thay đổi theo lớp |
|---|---:|---:|---:|
| Sketch riêng lẻ | 0,757 | 0,473 | 0,361 |
| Photo nguồn riêng lẻ | 0,574 | 0,309 | 0,305 |
| Trung bình cosine của sketch cùng lớp | 0,930 | 0,658 | 0,436 |
| Trung bình cosine của photo nguồn cùng lớp | 0,695 | 0,395 | 0,364 |
| Chi phí AP của sketch cùng lớp | 0,975 | 0,763 | 0,404 |
| Một thứ tự theo tổng chi phí ở nửa kia | 0,767 | 0,496 | 0 |
| Cận đối với một thứ tự chung ở nửa đo | 0,770 | 0,561 | 0 |

Mỗi hệ số thuộc thang −1 đến 1. Mức cao cho thấy một thứ tự gây lỗi lặp lại, không có nghĩa là truy hồi đúng hơn. Cột cuối trừ trung bình qua 24 lớp khỏi chênh lệch chi phí của mỗi cặp trước khi so, không sửa cosine. Một dấu không thay đổi theo lớp có tích tổng bằng 0. Bốn hàng sau hai hàng đầu cần thông tin nhiều nguồn để chẩn đoán. Hàng cuối là cận có nhãn dùng chính dữ liệu đang đo.

Chênh lệch sketch đơn trừ cận chung là −0,013 [−0,041, +0,015]. Chênh lệch sketch đơn trừ photo nguồn là +0,183 [+0,162, +0,206]. Sau khi bỏ phần chung trong chi phí, chênh lệch còn +0,056 [+0,040, +0,070]. Khi dùng trung bình cosine của 50 nguồn cùng lớp, mức tăng so với một sketch là +0,173 [+0,159, +0,186]. Từ trung bình cosine sang chi phí AP cùng lớp, tăng thêm +0,045 [+0,038, +0,053]. Khoảng đồng thời 95% cho năm kiểm tra, 50.000 bootstrap cụm lớp photo, seed 42.

[Điểm từng đối chứng](individual.csv) · [Năm chênh lệch](individual-tests.csv).

## 2. Đích là sketch hay photo?

[Kiểm tra đảo miền](reversal-protocol.md) dùng chênh lệch cosine của nửa nguồn còn lại làm đích thay cho chi phí AP. Nếu một miền dự báo tốt hơn trong mọi trường hợp thì dấu của ưu thế không phụ thuộc miền đích. Trong thực nghiệm, hướng ưu thế thay đổi.

| Miền đích của nửa nguồn kia | Dự báo bằng sketch đơn | Dự báo bằng photo nguồn đơn | Cùng miền trừ khác miền [95%] |
|---|---:|---:|---:|
| Sketch | 0,804 | 0,657 | +0,146 [+0,138, +0,156] |
| Photo nguồn | 0,651 | 0,807 | +0,156 [+0,147, +0,166] |

Sau khi trừ phần chung ở đích, lợi thế cùng miền còn +0,060 [+0,048, +0,073] ở sketch và +0,183 [+0,171, +0,194] ở photo. Sự trùng miền giải thích được một phần kết quả dự báo. Không suy ra sketch mang nhiều thông tin ngữ nghĩa hơn photo. Không dùng ảnh nguồn như một phương pháp truy hồi.

Với mỗi cặp photo sai, lấy hiệu giữa hai miền về mức ưa thích một photo hơn photo còn lại. Tách hiệu đó thành phần chung qua 24 lớp và phần dư có tổng bằng 0. Tích chéo của hai nửa nguồn cho tổng 0,0011155, trong đó phần chung là 0,0003753, phần riêng là 0,0007402. Hiệu chung trừ riêng −0,000365 [−0,000424, −0,000305]. Bốn so sánh miền và hiệu năng lượng dùng năm khoảng đồng thời. Tỷ lệ riêng 66,35% có khoảng mô tả [65,03%, 67,85%] theo 25 lớp photo. Kết luận chỉ áp dụng với phép chiếu lên các cặp sai đã xét.

[Số liệu đảo miền](reversal.csv) · [Hiệu](reversal-tests.csv) · [Phân rã](reversal-energy.csv).

## 3. Những bước cuối của ViT

Giữ nguyên toàn bộ vector gallery. Đọc 49 patch qua cùng đầu đọc ở 23 trạng thái có sẵn của sketch và photo nguồn. [Phân rã theo quỹ đạo](preference-path-protocol.md) đo phần chiếu của độ lệch tại mỗi trạng thái lên độ lệch cuối ở nửa nguồn khác. Các bước cộng chính xác thành tổng cuối. Chỉ ba bước sau được kiểm định. Cột thứ hai dùng đơn vị $10^{-6}$ của năng lượng lặp lại. Biên là cosine trung bình đúng lớp trừ sai lớp trên đủ 17.100 photo.

| Bước | Thay đổi phần lệch riêng [95%] | Thay đổi biên sketch [95%] |
|---|---:|---:|
| MLP 10 | +155,84 [+125,30, +189,55] | +0,11050 [+0,08099, +0,14506] |
| Attention 11 | +25,01 [+18,80, +31,65] | −0,01383 [−0,02187, −0,00515] |
| MLP 11 | +158,31 [+132,62, +184,54] | +0,08913 [+0,07182, +0,10951] |

Sáu khoảng đồng thời Bonferroni. Chỉ attention 11 thỏa cả hai điều kiện sàng lọc. Trong cùng đơn vị, phần thay đổi do phía sketch tại attention 11 là −6,74 và do photo là +31,75. Hai phần này là phân rã mô tả. Sự lệch có thể tăng do phía photo dù biên giảm được đo khi thay sketch. Phải kiểm tra sau khi MLP xử lý đầu vào mới trước khi suy ra tác động cuối cùng. [Thử nghiệm tiếp theo](bypass-results.md) đo đúng can thiệp đó.

[23 trạng thái](preference-path.csv) · [Sáu khoảng](preference-tests.csv) · [Mã tính](../../../experiments/ext1_visual_error_audit/preference_path.py) · [Tái lập](reproduce-bypass.md)
