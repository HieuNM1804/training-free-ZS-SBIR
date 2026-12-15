# Giữ photo, thay tên hoặc nét từ sketch khác

[Đổi chéo trong lớp](pairs.md) cho thấy điểm T nhạy hơn với việc thay bố cục nét so với việc thay tên. Nếu hai sketch mô tả cùng lớp, tên có thể vốn giống nhau. Phép thử này giữ ảnh mẫu và thay một kênh bằng thông tin từ mọi sketch khác trong split, tách thành ba nhóm.

- Vẽ lại từ cùng photo, loại chính truy vấn đang xét. Có 14.178 / 12.694 sketch có đối tác.
- Khác nguồn cùng lớp. Cả hai split có 100 nguồn mỗi lớp.
- Khác lớp. Mỗi nguồn đối thủ có tổng trọng số bằng nhau. Trong cùng nguồn chia đều cho các bản vẽ.

Các tensor đã được mã hóa riêng cho từng ảnh. Thực hiện phép đổi kênh sau khi chấm để phân tích, không sử dụng các điểm này trong API truy hồi. Ảnh đích cố định là nguồn đúng, nên đây là chiều **photo so với nhiều sketch** trong phép chẩn đoán. Chưa đo chất lượng truy vấn ngược trên một benchmark độc lập.

## Phép đo

Ở hàng thay p, giữ nguyên s của sketch thật để đọc mức khớp với mỗi trục của photo. Chỉ dùng p của sketch khác để tính lại trọng số từ trùng. Ở hàng thay s, giữ nguyên p và chỉ đưa tương phản của sketch khác vào. Hai hàng có cùng điểm T ban đầu. Bảng ghi tỷ lệ phần trăm điểm thật cao hơn điểm sau thay, mỗi ô Ext-1 / Ext-2. Hòa chia đôi. Đối chứng W, B1 và cosine dùng toàn bộ kênh liên quan của sketch thay thế.

| Phép đo | Vẽ lại | Khác nguồn cùng lớp | Khác lớp |
|---|---:|---:|---:|
| T, thay p | 50,020 / 49,838 | 50,644 / 50,869 | 60,873 / 62,409 |
| T, thay s | 50,004 / 50,110 | 68,584 / 68,601 | 70,451 / 69,565 |
| T, thay p, tráo trục | 49,915 / 50,219 | 50,115 / 50,181 | 51,111 / 47,091 |
| T, thay s, tráo trục | 49,970 / 50,000 | 66,609 / 65,226 | 68,376 / 66,654 |
| T, thay p, CLS và prompt photo hai phía | 50,095 / 50,221 | 50,387 / 50,720 | 61,349 / 62,759 |
| T, thay p, y đều | 49,969 / 49,980 | 50,149 / 49,930 | 55,663 / 54,770 |
| E, thay s | 50,000 / 50,000 | 71,109 / 70,499 | 73,246 / 71,939 |
| J, thay s | 50,000 / 50,000 | 70,927 / 70,567 | 72,940 / 71,866 |
| W | 50,000 / 50,000 | 52,424 / 52,264 | 97,108 / 96,468 |
| B1 mạnh | 50,000 / 50,000 | 55,721 / 56,270 | 96,880 / 95,925 |
| Cosine CLS | 50,000 / 50,000 | 56,144 / 57,130 | 94,160 / 92,543 |

**Vì sao có nhiều số đúng 50%?** Nếu điểm chỉ phụ thuộc ảnh nguồn và toàn bộ kênh bị thay thế thì đổi vai hai bản vẽ cùng nguồn làm phép so sánh đảo dấu. Mỗi cặp được đếm theo cả hai thứ tự với cùng trọng số. Trung bình 50% khi đó là hệ quả đại số, không chứng minh CLIP không nhận ra nét riêng. T với một kênh được giữ lại tránh đồng nhất thức này. [Phép đo H](pairs.md) là kiểm tra tương tác trực tiếp.

![Kết quả đổi kênh trên hai split Sketchy](channel-exchange.png)

## Ba giả thuyết

1. Với W và B1, thay từ một sketch cùng lớp sang khác lớp gây bước nhảy lớn hơn nhiều so với chuyển từ vẽ lại sang khác nguồn cùng lớp. Với W, bước nhảy thứ hai theo thay đổi miền lớp là 44,684 [42,296, 46,846] / 44,203 [41,505, 46,555] điểm phần trăm. Với B1 là 41,159 / 39,655 điểm.
2. Với T, thay p làm tỷ lệ thắng tăng 10,229 / 11,540 điểm phần trăm khi chuyển từ khác nguồn cùng lớp sang khác lớp, so với 1,867 / 0,963 khi thay s. Chênh lệch hai mức tăng là 8,362 [4,916, 11,915] / 10,576 [6,548, 14,848]. Chiều ngược lại, khi chuyển từ vẽ lại sang khác nguồn cùng lớp, thay p chỉ tăng 0,625 / 1,031 điểm, còn thay s tăng khoảng 18,58 / 18,49 điểm.
3. Tráo trục giữa các từ làm mất phần lớn bước nhảy theo lớp khi thay p. Hiệu chênh lệch giữa hai cách gắn tên là 9,233 [5,092, 13,636] / 14,630 [10,457, 19,043] điểm phần trăm.

Như vậy cả ba dự đoán đều có cùng chiều. Trên các phép đổi đã xét, phân bố từ nhạy với khác lớp, còn tương phản sketch có ích khi phân biệt ảnh nguồn trong một lớp. Từng thành phần có thể chứa cả hai loại thông tin. Không thể suy ra một dấu hiệu thuần ngữ nghĩa hay thuần hình dạng. B1 vẫn phân biệt các nguồn cùng lớp tốt hơn mức 50% trong chiều đối chứng này.

## Phát hiện phụ

Gọi r là phân bố từ sau khi biết hai ảnh rút trùng tên. Khi thay sketch khác lớp, xác suất tập trung C = Σ rᵢ² của truy vấn thật cao hơn 88,915% / 87,667% số lần. Khi chỉ đổi nguồn trong lớp, hai con số là 51,142% / 50,302%. C có thể chỉ phản ánh mức tập trung từ riêng của photo hoặc chính W. Cần kiểm tra chiều sketch cố định, phân nhóm photo nguồn và photo mở rộng, đồng thời kiểm soát W trước khi dùng C để thay đổi điểm.

[Mã chạy](../../../experiments/endpoint_rotation_average/donors.py) ở `762d0a25` · [Đổi từng kênh](../../../tf_sbir/endpoint_sketch_exchange.py) · [Ext-1](results/donors-sketchy_1.json) · [Ext-2](results/donors-sketchy_2.json). Cùng thiết lập và giới hạn suy luận như [phép xoay](README.md).

```text
python -m experiments.endpoint_rotation_average.verify_donors
python -m experiments.endpoint_rotation_average.figure
```
