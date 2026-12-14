# Hai sketch chọn khác ảnh vì tách xa hơn hay đổi hướng?

Trong [phép đo chuyển trạng thái](../cls-ranking-mechanism/README.md), khi thay query sau AR, nhiều cặp sketch thôi chọn cùng một ảnh. Tỷ lệ ghép đúng có ràng buộc lại giảm nhẹ. Một nguyên nhân có thể là hai sketch mở rộng góc với nhau dù thông tin về ảnh nào đúng không tăng. Phép thử dưới đây dựng lại hai **vector đơn vị** ở một góc khác, giữ nguyên mặt phẳng chứa cặp sketch và hướng của hai trục trong mặt phẳng.

## Khi nào cả hai đổi từ cùng chọn một ảnh sang chọn hai ảnh khác nhau?

Đặt α bằng nửa góc giữa hai sketch đơn vị. Lấy u theo hướng tổng và v theo hướng hiệu của chúng. Hai trục này vuông góc, nên có thể viết q₁ = cos(α)u + sin(α)v và q₂ = cos(α)u − sin(α)v. Chiếu hiệu hai photo p₁−p₂ lên v và u để được A và B. Hai biên chọn đúng có dạng

```text
a = sin(α)A + cos(α)B
b = sin(α)A − cos(α)B
```

- Ghép đúng có ràng buộc phụ thuộc dấu A nếu α dương.
- Để chọn hai photo khác nhau, α cần vượt ngưỡng atan2(|B|, |A|). Nếu A dương, cả hai chọn đúng. Nếu A âm, cả hai chọn sai. Khi hòa chia nửa điểm theo quy ước cũ.
- Có thể mở góc mà không làm tăng khả năng ghép đúng. Cùng một phép mở có thể tăng cả tỷ lệ cùng đúng lẫn cùng sai. Nhân hai biên của một cách đọc với cùng số dương không đổi phép tách này.

[Where Compositionality Hides, mục 4.3](https://arxiv.org/html/2611.30538v1) tách biên ghép và độ lệch trong bài toán hai ảnh, hai văn bản. [Mind the Gap](https://arxiv.org/abs/2203.02053) phân tích độ tập trung biểu diễn theo hình nón. Ở đây áp dụng hình học của hai vector đơn vị cho từng cặp đã ghép, thay riêng góc mở và đo các chuyển đổi trên cùng ảnh. Không dùng cặp truy vấn để chấm retrieval.

## Phân rã trên mọi cặp cùng lớp

Giữ α cũ nhưng lấy A, B mới, và ngược lại. Hai trường hợp tương ứng với các cặp vector đơn vị thực sự trong mặt phẳng của cách đọc cung cấp hướng. Lấy trung bình theo hai thứ tự thêm thay đổi. Phần hướng bao gồm cả hai trục sketch lẫn hướng hiệu photo, không thể gọi riêng là cải thiện ngữ nghĩa. Số liệu dưới đây là điểm phần trăm trong tỷ lệ **cả hai sketch độc lập chọn đúng ảnh**, Ext-1 / Ext-2.

| Thay đổi | Góc mở | Hướng | Tổng |
|---|---:|---:|---:|
| CLS gốc → CLS sau AR | +5,082 / +5,443 | −0,795 / +0,064 | +4,287 / +5,507 |
| CLS sau AR → cùng AR, query cố định | +1,336 / +1,589 | +1,398 / +1,451 | +2,734 / +3,040 |
| CLS cố định sau AR → thông điệp patch tương ứng | +5,709 / +6,090 | +0,071 / +0,195 | +5,781 / +6,285 |
| Thông điệp patch sau AR → cùng AR, query cố định | +0,964 / +1,206 | +1,229 / +0,781 | +2,193 / +1,987 |
| CLS gốc → thông điệp patch cố định sau AR | +12,353 / +13,263 | +0,449 / +1,569 | +12,801 / +14,832 |

Trong hàng cuối, nửa góc trung bình tăng từ 13,65° / 13,86° lên 26,33° / 27,10°. Khoảng 95% cho phần góc là [10,702, 14,038] / [11,634, 14,999] và cho phần hướng là [−0,900, 1,792] / [−0,288, 3,496]. Riêng góc cũng tăng tỷ lệ cả hai **cùng chọn sai** thêm 3,056 / 2,883 điểm. Phân rã trực tiếp đầu–cuối khác với cộng các thành phần qua nhiều can thiệp, vì hướng và góc có tương tác.

Nếu chỉ xét đổi query trên CLS sau AR, phần hướng đóng góp dương với khoảng [0,748, 2,033] / [0,416, 2,724]. Điều đó không có nghĩa hướng đã nhận đúng thêm vật thể. Thay đổi hướng cũng tăng tỷ lệ cả hai sai 0,445 / 0,348 điểm. Vai trò của góc phụ thuộc cách biểu diễn. Cần đối chiếu thêm trong không gian điểm và hạng của cùng những quyết định.

## Kiểm tra và giới hạn

[Đo](../../../experiments/paired_angle_factors/study.py) · [Công thức](../../../tf_sbir/paired_angle_factors.py) · [Đối chứng dựng lại hai vector](../../../tests/test_paired_angle_factors.py) · [Ext-1](results/angles-sketchy_1.json) · [Ext-2](results/angles-sketchy_2.json). Tính trên toàn bộ cặp khác ảnh nguồn, cùng quy tắc đếm của thí nghiệm trước. Tách riêng cặp khác lớp. Chuẩn hóa vector lần nữa ở float64, nên một số so sánh gần hòa lệch ở chữ số thập phân cuối. Không có trường hợp thiếu trục tổng hoặc hiệu trong cặp cùng lớp. Không can thiệp pixel, không thay điểm sử dụng khi truy hồi, không điều chỉnh theo tập test. Hai T4 Kaggle, seed 42, 5.000 lần lấy mẫu lại theo lớp. Khoảng 95% thăm dò chưa hiệu chỉnh nhiều phép thử.

```powershell
python -m experiments.paired_angle_factors.verify
python -m pytest tests/test_paired_angle_factors.py -q
```
