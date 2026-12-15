# Độ tin cậy riêng của từng photo có cần thiết không?

[Thí nghiệm tách đường của thông điệp cuối](../photo-preference-depth/paths.md) đổi thứ tự từ và dãy xác suất trên một ảnh. Đổi dãy có thể ảnh hưởng đến mọi photo theo cùng một quy luật hoặc có thể phụ thuộc photo nào nhận dãy đó. Phép thử này phân biệt hai khả năng bằng cách ấn định một dãy xác suất chung. Mỗi photo giữ **đúng thứ tự 601 từ ở đầu ra** trong suốt phép thử.

## Giả thuyết và cơ chế

Với ảnh gốc i, gọi rᵢ(w) là thứ hạng từ w, bắt đầu từ 1. Với photo seen j, gọi bⱼ(r) là xác suất lớn thứ r, không quan tâm tên từ. Lấy cả 4.096 dòng mốc, không dùng nhãn và không gộp ảnh trùng.

```text
b(r) = Σⱼ bⱼ(r) / 4096
ŷᵢ(w) = b(rᵢ(w))
W* = Σw p(w) ŷᵢ(w) = Eⱼ [Σw p(w) bⱼ(rᵢ(w))]
```

Mỗi ŷ là phân bố hợp lệ vì nó chỉ hoán vị b. Đẳng thức kỳ vọng áp dụng cho **điểm** W và cả G nhân W, do G giữ nguyên. Thứ hạng và AP không tuyến tính, nên không thể dùng AP của bảng trung bình làm kỳ vọng AP khi chọn ngẫu nhiên một dãy. Chương trình chỉ tính một b trước khi sử dụng, không lấy mẫu và không dùng ảnh test khác. Ở mỗi thời điểm, A của photo theo ŷ là một hằng số. Không thể tạo ưu tiên giữa hai photo chỉ bằng độ tập trung của dãy đó.

[Exact Feature Distribution Matching, CVPR 2022, thuật toán 1](https://arxiv.org/pdf/2203.07740) sắp và gán lại các giá trị giữa hai mẫu. [Zipf's Label Smoothing, ECCV 2022, mục 3](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136710104.pdf) sử dụng thứ tự để tạo nhãn mềm theo một luật lũy thừa khi học. Ở đây dùng trung bình theo hạng trên một bộ mốc cố định và không huấn luyện. Không xem thao tác sắp xếp hay thay dãy là phát minh mới. Câu hỏi riêng là khi giữ thứ tự của block cuối, thành phần phụ thuộc photo của dãy xác suất trước và sau thông điệp patch có cùng tác dụng không.

### Bốn trường hợp có cùng thứ tự

- **Riêng sau** dùng xác suất của chính photo khi có đầy đủ thông điệp patch. Đây là mốc so.
- **Chung sau** dùng b sau thông điệp. Đây là ứng viên duy nhất.
- **Riêng trước** dùng dãy của cùng photo ở góc 00. Cắt cả hai đường của thông điệp patch cuối, giữ phần tự chú ý và bias. Vẫn dùng thứ tự sau thông điệp.
- **Chung trước** dùng b của 4.096 photo seen ở góc 00, cùng thứ tự như trên.

Đối chiếu cả B1 × W với xác suất CLS gốc và WG đã khóa với xác suất photo phản chiếu. B1 giữ k = 601, β = 30. G sử dụng cùng 4.096 mốc, prior cục bộ của W ở sketch giữ k = 601, β = 10. Giữ riêng B1 và G làm mốc không nhân W. Chênh lệch giữa hiệu chung trừ riêng sau và hiệu chung trừ riêng trước kiểm tra vai trò của độ tin cậy khi thông điệp được mở.

## Kết quả pilot

Mỗi ô là Ext-1 / Ext-2. Dùng 800 / 672 sketch lấy bằng hàm băm đã cố định, 32 mỗi lớp. Mọi hàng photo kể cả trùng đều được giữ trên 17.100 / 12.552 dòng. mAP@all / mAP@200, số trượt ở K = 100 / 200. Đếm ảnh nguồn trong 10 kết quả đầu toàn gallery.

| Điều kiện | mAP | Thắng trong lớp (%) | Nguồn top 10 | Trượt lớp |
|---|---:|---:|---:|---:|
| B1 mạnh | 68,133 / 69,699 | 64,453 / 62,379 | 15 / 14 | 40 / 33 |
| B1 × W gốc, riêng sau | 73,746 / 72,382 | 60,932 / 60,745 | 11 / 10 | 61 / 37 |
| B1 × W gốc, chung sau | 72,546 / 72,654 | 62,374 / 61,015 | 14 / 20 | 45 / 33 |
| B1 × W gốc, riêng trước | 70,507 / 70,871 | 59,539 / 59,841 | 12 / 14 | 64 / 34 |
| B1 × W gốc, chung trước | 71,664 / 72,064 | 62,618 / 61,093 | 16 / 19 | 47 / 33 |
| G | 72,401 / 71,856 | 64,978 / 62,079 | 22 / 26 | 29 / 11 |
| WG riêng sau | 77,124 / 76,355 | 62,418 / 60,703 | 23 / 21 | 58 / 35 |
| WG chung sau | 76,057 / 75,496 | 63,831 / 61,175 | 21 / 24 | 49 / 33 |
| WG riêng trước | 75,149 / 74,340 | 61,669 / 60,872 | 20 / 19 | 59 / 30 |
| WG chung trước | 76,259 / 75,043 | 64,304 / 61,583 | 25 / 22 | 46 / 28 |

**Không qua điều kiện chạy toàn bộ.** Đổi từ riêng sau sang chung sau trong WG làm giảm mAP 1,066 [0,733, 1,429] / 0,859 [−1,041, 2,899] điểm. Tỷ lệ thắng trong lớp tăng 1,413 [0,175, 2,695] / 0,472 [−0,478, 1,537] điểm phần trăm. Có 13 / 3 lượt được cứu khỏi trượt, đổi lại 4 / 1 lượt trượt mới. A giữa các photo từ độ lệch chuẩn 0,154 / 0,142 về 0, nhưng A trung bình cũng tăng từ 0,259 / 0,228 lên 0,299. Bộ mốc có thể khác gallery về nội dung. Phép thử thay đồng thời biến thiên và mức trung bình.

**Dự đoán mức tăng tỷ lệ thắng lớn hơn sau khi nhận patch không đúng.** Ở WG, lợi thế của dãy chung so với riêng theo tỷ lệ thắng là +2,635 / +0,711 điểm trước và +1,413 / +0,472 sau. Hai khoảng của hiệu tương tác chứa 0. Ở mAP, dùng dãy chung giúp +1,110 / +0,702 điểm trước, nhưng gây thiệt khi dùng dãy sau. Tương tác là −2,176 [−3,712, −0,834] / −1,561 [−3,599, 0,235]. Điều này gợi ý nên tách độ tin cậy đầu vào khỏi phần thay đổi do thông điệp của từng ảnh. Trên Ext-2 với B1 × W gốc, hiệu dãy chung sau về mAP là +0,272, nên chưa có bằng chứng rằng dãy riêng sau luôn tốt hơn.

## Tái lập

[Thiết kế và điều kiện chuyển bước](../../../experiments/reference_rank_spectrum/study.py) · [Mã tính dãy](../../../tf_sbir/reference_rank_spectrum.py) · [Ext-1](results/spectrum-pilot-sketchy_1.json) · [Ext-2](results/spectrum-pilot-sketchy_2.json). T4 Kaggle, seed 42. Khoảng 95% lấy mẫu lại 5.000 lần theo lớp. Không chấm TU. So với [lượt gốc](../lexical-order-ceiling/README.md), kiểm tra lại từng AP và P ở cả hai nền và hai điểm nhân W. Có một khác biệt biên 0,01 về P@100 của G trên pilot Ext-1. Sai lệch trung bình tuyệt đối của mỗi chỉ số đều dưới 0,00002 trên thang 0–1.

```powershell
python -m pytest tests/test_reference_rank_spectrum.py -q
python -m experiments.reference_rank_spectrum.verify
```
