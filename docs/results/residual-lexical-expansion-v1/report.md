# Mở rộng từ mô tả bằng phần embedding sketch nằm ngoài tám từ baseline

**Kết quả full benchmark.** mAP giảm trên cả ba bộ. Phép kiểm tra độc lập trên 512 sketch mỗi bộ xác nhận sketch vẫn phân biệt được một phần ảnh đúng và sai lớp khi điểm text của hai ảnh gần như bằng nhau. Cosine sketch–RGB gốc giữ thông tin đó tốt hơn phép chiếu tách riêng phần nằm ngoài tám từ.

| Benchmark | Sketch | RGB | mAP (%) | Δ mAP (điểm) | Precision (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sketchy-Ext-1 | 14179 | 17100 | 55.878 | -10.774 | 63.789 |
| Sketchy-Ext-2 | 12694 | 12552 | 53.997 | -14.446 | 51.037 |
| TU-Berlin-Ext | 2130 | 27262 | 61.964 | -6.101 | 68.369 |

Δ tính theo baseline 601 từ, β = 30, k = 8. Hai split Sketchy dùng lần lượt mAP@all và P@100, mAP@200 và P@200. TU-Berlin dùng mAP@all và P@100. Phương pháp đã chạy trên toàn bộ query và gallery với evaluator KD-SBIR. Cấu hình được khóa ở commit `49bb10f`. Cả ba split đều đã được khảo sát trong quá trình nghiên cứu. [Kiểm chứng](validation.json) · [KD-SBIR](https://github.com/HieuNM1804/KD-SBIR)

## Cách truy hồi và nguyên nhân giảm điểm

Lấy tám từ mà baseline chọn cho sketch. Chiếu embedding sketch lên không gian do tám vector từ này tạo ra. Phần chiếu giữ nguyên cả tám điểm cosine. Trong 19.399 từ Open Images bổ sung, một từ chỉ được vào danh sách nếu điểm của nó vượt từ thứ tám khi dùng toàn bộ sketch và tụt xuống dưới hoặc bằng ngưỡng khi chỉ dùng phần chiếu. Xếp hạng lại các từ được phép, lấy tám từ và dùng softmax β = 30 để tạo một query text duy nhất. Điểm retrieval là cosine giữa query text và embedding RGB gốc. [Giao thức và nguồn prior art](../../../experiments/residual_lexical_expansion/protocol.md)

Mỗi sketch bị thay trung bình **7.28 / 7.29 / 6.65 trong tám từ**. Trên các lớp vốn có tên chính xác trong 601 từ, tỷ lệ giữ được tên đó trong top tám giảm từ **78.10 / 71.28 / 79.39%** xuống **39.80 / 34.20 / 55.96%**. Khi giữ nguyên số từ thay, vị trí và từng trọng số rồi chọn danh từ bổ sung theo cosine toàn sketch, mAP cao hơn phương pháp chính **2.899 / 3.440 / 2.705 điểm**. Điều kiện vượt ngưỡng xác định đúng phần embedding khiến một từ được chọn. Nó không đảm bảo từ đó mô tả đúng lớp cần tìm. [Sketchy-Ext-1](sketchy_1.json) · [Sketchy-Ext-2](sketchy_2.json) · [TU-Berlin-Ext](tuberlin.json)

## Khi thay phần nằm ngoài tám từ bằng thông tin từ ảnh đã biết lớp

Trên 512 sketch mỗi bộ, thay riêng hướng nằm ngoài không gian tám từ bằng hướng của ảnh cho trước, giữ nguyên độ dài hai thành phần và tám cosine ban đầu. Đọc lại tám từ tốt nhất từ danh sách tám từ gốc và 19.399 từ bổ sung. Bảng ghi mức thay đổi mAP chẩn đoán tính bằng điểm so với cùng phép đọc trên sketch ban đầu. Mọi ảnh cung cấp thông tin và bản trùng embedding đều được loại khỏi gallery của sketch đó. Mỗi cặp Sketchy dùng một ảnh mẫu riêng. [Cách chọn ảnh và đối chứng](../../../experiments/residual_lexical_expansion/donors.py)

| Benchmark | Ảnh mẫu cùng vật thể | Ảnh khác cùng lớp | Ảnh sai lớp |
| --- | ---: | ---: | ---: |
| Sketchy-Ext-1 | +18.062 | +21.401 | -41.156 |
| Sketchy-Ext-2 | +30.341 | +32.158 | -42.686 |
| TU-Berlin-Ext | Không có cặp ảnh mẫu | +15.801 | -44.352 |

Ảnh khác cùng lớp cũng tạo được hiệu ứng trên cả ba bộ. Kết quả cho thấy hướng bên ngoài tám từ có thể mang thông tin phân biệt lớp từ RGB ngay cả khi tám điểm cũ giữ nguyên. Phép thay dùng nhãn hoặc liên kết với ảnh mẫu, nên chỉ có giá trị chẩn đoán.

## Chính sketch còn giúp xếp hạng ở mức nào?

Giữ nguyên 512 sketch và các hàng gallery được phép như trên. Với mỗi ảnh đúng lớp, lấy ảnh sai lớp gần nhất ở mỗi phía của điểm text. So điểm ảnh đúng với từng ảnh sai rồi lấy trung bình trong mỗi sketch. Điểm text đạt đúng 50% theo thiết kế. Đối chứng ngẫu nhiên xoay không gian tám chiều nhưng bảo toàn độ dài thành phần sketch bị bỏ ở từng query. [Giao thức ghép cặp](../../../experiments/residual_lexical_expansion/matched_protocol.md) · [Kiểm chứng độc lập](conditional-validation.json)

| Phạm vi và benchmark | Sketch có đủ cặp | Ảnh đúng được ghép | Cosine gốc (%) | Ngoài tám từ (%) | Không gian ngẫu nhiên (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sketchy-Ext-1 · toàn gallery | 512 | 234032 | 54.70 | 53.69 | 53.59 |
| Sketchy-Ext-1 · trong top 100 | 180 | 5624 | 60.02 | 59.61 | 59.33 |
| Sketchy-Ext-2 · toàn gallery | 512 | 240304 | 56.05 | 55.15 | 54.68 |
| Sketchy-Ext-2 · trong top 200 | 311 | 24577 | 56.33 | 56.31 | 55.46 |
| TU-Berlin-Ext · toàn gallery | 512 | 357609 | 56.30 | 56.13 | 56.04 |
| TU-Berlin-Ext · trong top 100 | 214 | 8311 | 55.13 | 54.61 | 54.86 |

Trên toàn gallery, chênh lệch tỷ lệ thắng giữa phép tách theo tám từ và không gian ngẫu nhiên là **+0.10 / +0.48 / +0.08 điểm**. Khoảng tin cậy bootstrap theo lớp chứa 0 trên Ext-1 và TU-Berlin. Trên Ext-2 khoảng này là **0.03 / 0.90 điểm** (hai đầu mút). Có tín hiệu thị giác sau khi đã kiểm soát điểm text. Chưa có bằng chứng rằng hướng riêng do tám từ xác định giúp khai thác tín hiệu đó nhất quán. Tỷ lệ thắng là thước đo so sánh cặp. Bảng kết quả đầu báo cáo là mAP và precision chính thức.

[Mã phương pháp](../../../experiments/residual_lexical_expansion/expansion.py) · [Bằng chứng benchmark](evidence.zip) · [Bằng chứng ghép cặp](conditional-evidence.zip)
