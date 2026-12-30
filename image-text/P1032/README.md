# P1032–1042 · CLIP giữ lại gì ngoài trung bình attention?

**Lỗi cần giải thích**. Có truy vấn mà P376 chấm một ảnh sai cao gấp đôi ảnh đúng. Phần biến thiên giữa 49 patch còn phân biệt được một số cặp như vậy. Thay biểu diễn bằng moment bậc hai khiến nhiều ảnh đúng tụt hạng. Cần kiểm tra mức độ trùng thông tin với trung bình. [Tiêu chí trước khi đo](plan.md).

## Phép đo

Với mỗi head h, gọi a là attention trên 49 patch, m là tổng aᵢvᵢ. Giữ trọng số cố định, thay từng vᵢ bằng m vẫn cho cùng đầu ra. Đặt Rᵢ = concatₕ √aₕᵢ(vₕᵢ−mₕ). P1033 so cosine giữa RᵀR của hai ảnh. Tử số bằng tổng bình phương các tích vô hướng giữa các hàng. Các khối chéo giữa hai head chứa trọng số √(aₕᵢaₖᵢ). Biểu diễn này có thể tương quan với m. Tính bất biến đại số chưa chứng minh thông tin độc lập hay cơ chế mất hình dạng.

Mẫu cũ P930 dùng 1.000 / 840 sketch và đủ 17.100 / 12.552 photo. Giữ mọi bản trùng. Một sketch RGB, từng photo độc lập, CLIP B/32 đóng băng. N49 cho sketch và F49 cho photo. P376 dùng từ điển 32.875, β 90. Hai tập phát triển, không mở TU. Kaggle offline, mỗi split một T4. Bootstrap cụm lớp ghép 10.000 lần seed 42. Cặp và nhãn chỉ ở evaluator. Không chấm lại theo danh sách rút gọn.

| Trên mẫu | Ext-1 @all | Ext-2 @200 |
|---|---:|---:|
| P376 tái lập | 76,238 | 74,810 |
| Moment thay cho P376 | 70,624 | 66,153 |
| Chênh mAP với CI 95% | −5,614 [−8,255, −2,769] | −8,657 [−13,529, −4,094] |
| Tốt hơn trong hai cách theo nhãn từng truy vấn | 78,556 | 78,634 |

P1034 loại cả phép thay thế và lựa chọn nguyên truy vấn trong hai cách này trên mẫu. Ext-1 @200 tương ứng 82,603 và 79,117. [Chấm đủ gallery](effects1034.csv) · [Kiểm tra KD](effects1035.csv). Sai khác AP lớn nhất giữa P1032 và P931b dưới 2,4e−7. Sai số kiểm tra tổng có trọng số dưới 1,5e−6.
## Tại sao phép kiểm tra cặp có thể gây hiểu nhầm?

[P1033](results.csv) giữ một ảnh đúng và hai ảnh sai có tỷ số điểm xấp xỉ 2 và 1/2 so với ảnh đúng. Trên 15.573 / 13.060 bộ ba, tỷ lệ sửa trừ tỷ lệ phá là +33,58 / +23,59 điểm phần trăm. Tính quan hệ láng giềng 4 hướng thay cho moment làm giảm 20,16 / 8,53 điểm. [P1034](effects1034.csv) đổi chiều ghép, cố định ảnh sai trong top 200 và lấy hai ảnh đúng. Chỉ 251 / 467 sketch đủ điều kiện. Chênh vẫn dương +29,40 / +9,13. Các bộ ba đã cân bằng số cơ hội sửa và phá. Phép đo này không giữ tần suất, vị trí hay ảnh hưởng của lỗi trên bảng hạng thật.

[P1035](effects1035.csv) tính lại trên tất cả các hạng. Top 1 được sửa ở 65 / 52 sketch và bị phá ở 79 / 113 sketch. Tại Ext-1, 5,59 trong 5,61 điểm mất ứng với các số hạng precision từ ảnh đúng thứ 11 trở đi. Với Ext-2, trung bình 76,90 ảnh đúng rời top 200 và 58,35 ảnh đúng lọt vào. Các số hạng từ ảnh đúng thứ 11 đến số hit chung làm mất 4,55 điểm. Phần còn lại do số hit và mẫu số thay đổi mất 3,80 điểm, xem công thức trong plan. Không quy riêng khoản này cho số ảnh rời top 200.

[P1036](effects1036.csv) thấy nhiều ảnh sai lặp lại ở các lớp sketch khác. Sau cân bằng cả số lượng lẫn cặp lớp theo [P1037](effects1037.csv), số lần tái xuất thừa của ảnh sai mới so với ảnh sai bị đẩy ra còn +0,559 [0,037, 1,046] và −0,242 [−1,124, 0,449]. Loại giải thích chung. [P1038](effects1038.csv) so phần năng lượng cùng dấu và ngược dấu sau ghép điểm P376 cùng moment. Chỉ thắng 48,02% / 43,39%. Loại.

## P1039–1048 · Phạm vi ảnh hưởng của lỗi cục bộ

Trên 13.179 / 11.854 sketch ngoài mẫu đầu, AP P376 khớp P1028. [P1042](effects1042.csv) ghép đồng thời điểm P376 và hai cosine, còn 1.633 / 3.277 truy vấn. [P1044](effects1044.csv) loại hướng trung bình làm tỷ lệ chọn đúng giảm 4,89 / 4,83 điểm phần trăm so với đối chứng cùng năng lượng. [P1045](effects1045.csv) chưa xác lập khác biệt hai phía trên cặp xếp sai. [P1046](effects1046.csv) và [P1047](effects1047.csv) chưa cô lập được một thành phần ổn định. [P1048](effects1048.csv) cho đổi mọi so sánh dính tới ảnh của các cặp đã ghép, cận chỉ 76,52 / 76,62 toàn tập. Loại phạm vi này.

## P1049–1051 · Một lớp có thể gây nhiều lỗi

| Hậu kiểm toàn tập | Ext-1 @all | Ext-2 @200 |
|---|---:|---:|
| P376 không nhãn | 76,44 | 75,32 |
| Hạ cả lớp của ảnh sai đầu tiên | 80,73 | 84,20 |
| Xóa riêng từ chỉ lớp đó | 77,37 | 76,50 |
| Chiếu sketch để hạ logit tên lớp về trung bình nếu cao hơn | 77,51 | 78,42 |

Ba dòng cuối cần đáp án. [P1049](effects1049.csv) giữ tất cả ảnh. [P1050](effects1050.csv) giữ photo cố định. [P1051](effects1051.csv) gọi D là đưa cả lớp gây nhầm xuống cuối và S là phép chiếu. Khoảng cách AP(D) − AP(S) tách đúng thành AP(DS) − AP(S), còn mất 1,92 / 4,40 điểm do lớp ấy, cộng AP(D) − AP(DS), mất 1,29 / 1,38 trên phần còn lại. Chỉ Ext-2 cho chênh hai phần có CI 95% dương. Không suy ra có thể hạ cả lớp khi không có nhãn. Hai split đều đã dùng phát triển.
