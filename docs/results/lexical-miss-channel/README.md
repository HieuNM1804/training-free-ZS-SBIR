# Khi đồng thuận về từ làm tăng mAP nhưng khiến nhiều truy vấn trượt hoàn toàn

Tính một lần trượt khi không có photo đúng lớp trong top 100 của Ext-1 và TU, hoặc top 200 của Ext-2. Đây là chỉ số bổ sung để phân tích lỗi. Các chỉ số chính vẫn là mAP và precision theo KD-SBIR. So sánh trên tất cả truy vấn, cùng gallery, đúng thứ tự, giữ cả ảnh trùng.

| Phương pháp | Ext-1 mAP / số lần trượt | Ext-2 mAP / số lần trượt | TU mAP / số lần trượt |
|---|---:|---:|---:|
| B1 k = 601, β = 30 | 68,460 / 1.075 | 69,887 / 691 | 69,852 / 88 |
| Nhân B1 với đồng thuận 601 từ của CLS gốc | 74,322 / 1.351 | 71,549 / 986 | 74,154 / 189 |
| [Đối chiếu B1 theo từng patch và phản chiếu](../local-lexical-agreement/README.md) | 76,348 / 1.151 | 75,121 / 726 | 74,689 / 106 |
| Giữ xác suất không thống nhất tên | 76,169 / 1.117 | 75,069 / 674 | Chưa đo |

Nhân B1 với đồng thuận từ làm tỷ lệ trượt tăng **1,95 [0,86, 3,05] / 2,32 [0,84, 4,18] / 4,74 [3,27, 6,31] điểm phần trăm**. Trên TU, sửa 10 trường hợp và làm hỏng 111 trường hợp vốn có ít nhất một ảnh đúng. Các khoảng 95% dùng 5.000 lần lấy mẫu lại theo lớp. Việc mAP tăng đồng thời với số lần trượt trên cả ba tập cho thấy vấn đề phân bố lợi ích giữa các truy vấn. [Đối chứng khi giữ nguyên ảnh đúng và thay tập ảnh gây nhầm](../shared-query-distractors/README.md)

## Phân biệt đồng thuận do cùng từ với đồng thuận do cả hai đều mơ hồ

Với mỗi sketch, pᵢ là phân bố tên từ patch i, aᵢ là trọng số của patch và b là phân bố B1 nhân exp(Δ) rồi chuẩn hóa, Δ là thay đổi logit sau phản chiếu. Gọi r = √b, v = Σᵢ aᵢ √pᵢ và Z = r·v. Xác suất từ trước khi chuẩn hóa ở [nhánh cục bộ](../local-lexical-agreement/README.md) chính là r ⊙ v.

Có thể chọn một từ theo (pᵢ + b)/2 và chấp nhận nó với xác suất 2√(pᵢ b)/(pᵢ + b) tại từ đó. Tổng xác suất chấp nhận bằng Z. Phần còn lại bằng trung bình theo vị trí của bình phương khoảng cách Hellinger giữa hai phân bố. Đặt phần chưa chấp nhận trên phân bố đều cho biểu diễn q = r ⊙ v + (1 − Z)/601. Đây là phép lấy kỳ vọng tường minh, không sinh mẫu. Khi so với photo có phân bố từ y, tích q·y bằng Z lần đồng thuận đã chuẩn hóa cộng (1 − Z)/601.

**Phản ví dụ.** Hai nguồn cho phân bố đều trên mọi từ thì Z = 1 ngay cả khi chúng không phân biệt được gì. Giữ các giá trị của r và v nhưng hoán vị tên từ của r. Trung bình chính xác qua mọi hoán vị là Z₀ = Σr Σv / 601. Lớn nhất là Z₊ khi xếp cả hai dãy cùng chiều. Hiệu chỉnh dùng phần vượt đối chứng (Z − Z₀)/(Z₊ − Z₀), chặn trong [0, 1] và trả 0 khi không có khả năng phân biệt. Chỉ hệ số tin cậy thay đổi. Tên và xác suất đã chuẩn hóa giữ nguyên.

## Cùng một vật thể, bản vẽ nào dễ trượt?

Có 714 / 468 photo nguồn có cả sketch trượt và sketch tìm thấy ảnh đúng khi dùng nhánh cục bộ. Xét mọi cặp khác kết quả cùng nguồn. Cho mỗi photo trọng số bằng nhau. Bảng ghi xác suất đại lượng ở bản vẽ trượt **cao hơn** ở bản vẽ thành công, chia đôi điểm khi hòa. Khoảng tin cậy lấy mẫu lại theo lớp. Các cặp này chỉ xuất hiện sau khi chấm xong.

| Đại lượng | Ext-1 | Ext-2 |
|---|---:|---:|
| Đồng thuận Z | 58,37% [52,08, 64,66] | 56,66% [51,57, 62,18] |
| Kỳ vọng sau hoán vị Z₀ | 61,69% [54,88, 68,56] | 59,64% [54,22, 66,55] |
| Phần vượt hoán vị Z − Z₀ | 35,27% [30,08, 40,37] | 39,99% [32,21, 47,19] |
| Hệ số đã hiệu chỉnh | 38,66% [33,01, 44,18] | 40,31% [32,53, 46,75] |
| Entropy của phân bố đã chuẩn hóa | 66,36% [60,09, 72,98] | 61,54% [55,13, 69,12] |

Z trung bình tăng 0,0270 / 0,0241 trên bản vẽ trượt. Thành phần Z₀ tăng 0,0385 / 0,0318, còn phần vượt hoán vị **giảm** 0,0115 / 0,0077. Đây là phép tách cộng chính xác. Hiệu ứng đảo chiều khi xét phần vượt hoán vị. Khi mỗi nguồn chỉ lấy cặp gần nhau nhất về entropy, tỷ lệ của Z còn 51,82% / 50,64% và của Z − Z₀ còn 42,72% / 48,93%. Khoảng của phần vượt hoán vị trên Ext-2 lúc này gồm 50%. Độ tập trung Σp² của phân bố đã chuẩn hóa vẫn cho 38,80% [34,57, 43,04] và 42,09% [35,35, 48,19]. Phép ghép gần nhất chưa cân bằng hoàn toàn entropy. Chưa chứng minh rằng Z hiệu chỉnh tốt hơn chỉ dùng mức tập trung. [Mã đối chiếu bản vẽ](../../../experiments/lexical_miss_channel/redraw.py)

## Dự báo trượt tốt hơn có giúp tăng mAP?

| Cách giữ trọng số cho phần đã thống nhất | Ext-1 mAP / trượt | Ext-2 mAP / trượt |
|---|---:|---:|
| Luôn giữ 100% | 76,348 / 1.151 | 75,121 / 726 |
| Hằng số 0,5 | 76,241 / 1.127 | 75,047 / 691 |
| Z | 76,169 / 1.117 | 75,069 / 674 |
| Z₀ | 76,120 / 1.105 | 75,052 / 665 |
| Z₊ | 76,188 / 1.124 | 75,082 / 679 |
| Hệ số đã hiệu chỉnh | 76,262 / 1.123 | 75,061 / 703 |
| Độ tập trung đã trừ mức đều | 72,233 / 836 | 72,073 / 337 |

Giữ Z sửa được 48 / 55 lần trượt và tạo thêm 14 / 3 lần trượt. Thay đổi tỷ lệ trượt là −0,240 [−0,363, −0,129] và −0,410 [−0,672, −0,186] điểm phần trăm. Cả hai thay đổi mAP đều âm. Với độ tập trung, cả hai split giảm số lần trượt nhưng giảm hơn ba điểm mAP. Tín hiệu dùng để nhận biết lỗi chưa cho biết nên giảm độ tin vào từ bao nhiêu. Thí nghiệm không đạt điều kiện chuyển TU đã ghi trong mã.

## Giới hạn chính xác khi thay một trọng số duy nhất

Đặt W là độ đồng thuận từ và G là phần điểm còn lại. Mỗi photo có điểm tuyến tính theo t trong đoạn [0, 1] từ WG đến G/601. Với từng truy vấn, một ảnh sai đứng trước mọi ảnh đúng trên giao của các khoảng bất đẳng thức tuyến tính so với từng ảnh đúng. Sắp các đầu mút và đếm số ảnh sai nằm trên đường bao điểm cao nhất của ảnh đúng, ta tìm tất cả khoảng t mà có ít nhất một ảnh đúng trong top K. Mọi dòng photo trùng vẫn được tính với đầy đủ số lần xuất hiện. Chỉ dùng phân tích có nhãn này để xác định giới hạn, không đưa t của từng sketch vào phương pháp.

| Trong các truy vấn trượt của nhánh cục bộ | Ext-1 | Ext-2 |
|---|---:|---:|
| Trượt khi t = 0 | 1.151 | 726 |
| Có ít nhất một khoảng t sửa được | 541 | 513 |
| Đã sửa được khi t = 1, chỉ giữ G | 537 | 511 |
| Chỉ sửa được bằng t ở giữa | 4 | 2 |
| Không thể sửa trên đường này | 610 | 213 |
| Trung vị t nhỏ nhất trên nhóm có thể sửa | 0,946 | 0,929 |

Đây là giới hạn cho khả năng có ít nhất một ảnh đúng của họ nội suy đã nêu. Không phải giới hạn cho mAP hoặc các phương pháp thay đặc trưng. Phân tích dùng tích số thực trước phép biến đổi float32 của bộ chấm, tính riêng thứ hạng cao hơn nghiêm ngặt và chỉ tính khoảng có độ dài dương. Ở trọng số Z, số truy vấn trượt lệch 0 / 1 so với cách chấm chính. Bảng mAP và số lần trượt chính thức luôn dùng bộ chấm chuẩn. [Đường bao và kiểm tra vét cạn](../../../tests/test_erasure_envelope.py) · [Ext-1](results/envelope-sketchy_1.json) · [Ext-2](results/envelope-sketchy_2.json)

## Phạm vi kết luận

[CaSED, NeurIPS 2023](https://arxiv.org/pdf/2306.00917) tạo tập từ ứng viên bằng truy hồi và phân tích caption từ cơ sở dữ liệu ngoài. Ở đây giữ từ điển 601 từ, đo rủi ro khi buộc các nguồn đồng ý và chỉ can thiệp vào phần bằng chứng chưa thống nhất. [Querybank Normalisation, CVPR 2022](https://arxiv.org/pdf/2112.12777) dùng một ngân hàng truy vấn để nhận diện ứng viên thu hút nhiều truy vấn. Ở đây các hệ số được tính từ một ảnh, không dò ứng viên qua thống kê gallery. Câu hỏi nghiên cứu còn mở là cách xử lý ảnh sai có điểm đồng thuận cao khi điều chỉnh một hệ số cho toàn sketch không đủ.

Hai T4, một ảnh gốc, cùng ViT-B/32, cùng 4.096 mốc seen chưa gắn nhãn, hạt giống 42. Các nhãn chỉ phục vụ đánh giá và chẩn đoán. [Công thức](../../../tf_sbir/lexical_miss_channel.py) · [Đối chứng hoán vị](../../../experiments/lexical_miss_channel/negative_control.py) · [Hiệu chỉnh](../../../experiments/lexical_miss_channel/adjusted.py) · [Mã đường bao](../../../tf_sbir/erasure_envelope.py)

```powershell
python -m experiments.lexical_miss_channel.verify
python -m experiments.lexical_miss_channel.risk
python -m experiments.lexical_miss_channel.redraw
python -m pytest tests/test_erasure_envelope.py tests/test_lexical_miss_channel.py -q
```
