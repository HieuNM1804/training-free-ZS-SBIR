# Kiểm tra từ khi đã biết hai bản đồ cùng dấu

[Thử nghiệm đồng thời](README.md) tăng số lần tìm đúng nguồn nhưng giảm mAP so với WG. Khi lấy trung bình các kiểm tra không gian theo tất cả các từ của photo, phần lớn lợi thế trong lớp vẫn còn. Nếu điểm thưởng cho mọi photo có bố cục phù hợp, hai ảnh có cùng từ nhưng khác tư thế có thể tụt hạng chỉ vì bố cục.

## Cơ chế điều kiện

Giữ nguyên các ảnh, cách đọc bản đồ, phân bố và xác suất Cᵥ trùng dấu trên siêu phẳng ngẫu nhiên. W = Σᵥ pᵥ yᵥ đo xác suất trùng tên. Trong một cặp ảnh, gọi Z = Σᵥ yᵥ Cᵥ là xác suất trùng dấu khi rút từ phía photo trước khi biết từ của sketch. Z đã phụ thuộc vào hình học của sketch vì mọi Cᵥ đều dùng cùng bản đồ s.

```text
Y⁺ᵥ = yᵥ Cᵥ / Z                     Y⁻ᵥ = yᵥ(1 − Cᵥ) / (1 − Z)
S⁺ = G Σᵥ pᵥ Y⁺ᵥ                   S⁻ = G Σᵥ pᵥ Y⁻ᵥ
Sđồng thời = 2 Z S⁺                 Strung bình = 2 Z WG
Z S⁺ + (1 − Z) S⁻ = WG
```

S⁺ tính xác suất trùng từ **khi biết hai dấu trùng nhau**, nhân G. Nó chỉ thay điểm giữa hai ảnh khi mức ủng hộ không gian khác nhau giữa các từ và có hiệp phương sai khác 0 với p. Nếu Cᵥ bằng nhau ở mọi từ, S⁺ và S⁻ đều bằng WG với bất kỳ bố cục nào. Nếu Z bằng 0 hoặc 1 thì sự kiện bất khả thi mặc định giữ y. Kiểm tra trên GPU không gặp trường hợp này.

Về đại số, S⁺ − WG = G Covᵧ(p,C) / Z. Chuẩn hóa theo kỳ vọng biên có liên hệ với [Domain Conditional PMI, EMNLP 2021](https://aclanthology.org/2021.emnlp-main.564.pdf). Ở đây sử dụng xác suất hai sự kiện trong một cặp ảnh và tính trực tiếp cả hai điều kiện để kiểm tra định luật xác suất toàn phần. Không có truy vấn phụ, thống kê gallery, thay đổi β hoặc tham số mới. Phép chia xác suất là hệ quả của điều kiện đã chọn. Giả định cần kiểm chứng là việc tách phần thưởng bố cục có phục hồi mAP mà vẫn tăng khả năng tìm ảnh mẫu hay không.

Đối chứng S⁻ dùng dấu khác nhau. Đối chứng tráo tên thay Cᵥ bằng cùng hoán vị cho mọi photo, tính lại cả Z. Đối chứng toàn vị trí thay không gian ba bản đồ bằng X đủ 49 hàng. Mục đích là kiểm tra giá trị riêng của việc nén vào ba hướng.


## So sánh ghép cặp trên pilot

Dùng đủ gallery và cùng 800 / 672 sketch. Thắng là xác suất photo mẫu đứng trên một photo khác cùng lớp với trọng số 1/2 khi bằng điểm. Mỗi cặp số ghi Ext-1 / Ext-2. Mỗi điểm trên thang 100.

| Điểm | mAP | Thắng (%) | Trúng nguồn ở top 10 | Trượt lớp ở top 100 / 200 |
|---|---:|---:|---:|---:|
| WG | 77,124 / 76,354 | 62,418 / 60,703 | 23 / 21 | 58 / 35 |
| S⁺ | 77,178 / 76,341 | 62,774 / 61,142 | 23 / 24 | 58 / 36 |
| S⁻ | 77,015 / 76,224 | 61,749 / 59,765 | 23 / 21 | 58 / 33 |
| Tráo từ | 77,094 / 76,359 | 61,985 / 60,753 | 23 / 21 | 57 / 34 |
| Toàn bộ X | 77,164 / 76,297 | 62,917 / 61,204 | 22 / 21 | 57 / 35 |

S⁺ so với WG tăng trung bình đều 0,02074 điểm mAP. Từng split thay đổi +0,0546 [0,0055, 0,1163] / −0,0131 [−0,1283, 0,1082]. Tỷ lệ thắng trong lớp tăng 0,355 [0,149, 0,519] / 0,438 [0,217, 0,641] điểm phần trăm. Trên đường CLS gốc với B1 × W, thay đổi mAP là +0,124 / +0,166. Chỉ S⁺ trên WG đạt điều kiện để tiếp tục theo [kế hoạch pilot](../../../experiments/word_spatial_agreement/condition.py). Không chọn lại biến thể sau khi xem điểm.

## Tách phần thưởng bố cục khỏi thông tin riêng của từng từ

A = WG, B = 2 Z WG, C = S⁺, D = 2 Z S⁺. Với mỗi đại lượng x sau xếp hạng, lấy trung bình đóng góp ở hai thứ tự bật thành phần.

```text
Phần chung   = [(xB − xA) + (xD − xC)] / 2
Phần theo từ = [(xC − xA) + (xD − xB)] / 2
Tương tác    =  xD − xC − xB + xA
```

Hai phần cộng đúng thành xD − xA. Mỗi phần nhận một nửa tương tác. Đây là phép quy trách nhiệm cho bốn can thiệp đã định nghĩa, không tách hoàn toàn ngữ nghĩa khỏi cấu trúc vì Z vẫn dùng phân bố từ của photo. Trên pilot, 88,64% / 87,78% phần tăng tỷ lệ thắng thuộc phần chung. Trong số 32 / 25 lượt D mới tìm được nguồn ở top 10 so với A, B cũng tìm được 28 / 21 lượt, C chỉ tìm được 1 / 3 lượt. Hai nhóm có thể giao nhau.

## Toàn bộ Sketchy

[Chương trình đã khóa](../../../experiments/word_spatial_agreement/full.py) chấm lại từ pixel, lần lượt 14.179 × 17.100 và 12.694 × 12.552 cặp. Mọi ảnh trùng được giữ. Một Tesla T4 cho mỗi split, 32 sketch mỗi lô, chấm tối đa 512 photo mỗi khối. Cùng evaluator KD-SBIR và kiểm tra đối chiếu trực tiếp định kỳ. Mỗi dòng dùng cùng G và cùng hai phân bố từ đã khóa. Mốc B1 dùng trực tiếp kết quả chuẩn trên cùng thứ tự query.

| Phương án | mAP | P@100 / P@200 | Thắng (%) | Trúng nguồn top 10 | Trượt |
|---|---:|---:|---:|---:|---:|
| G | 71,981 / 71,437 | 79,533 / 68,789 | 63,991 / 62,289 | 585 / 528 | 702 / 275 |
| A. WG | 76,964 / 75,498 | 80,512 / 73,694 | 61,925 / 60,892 | 417 / 494 | 1.166 / 710 |
| B. Chung | 76,700 / 75,464 | 80,490 / 73,596 | 64,754 / 63,850 | 717 / 652 | 1.144 / 732 |
| C. S⁺ | 77,021 / 75,512 | 80,546 / 73,751 | 62,368 / 61,315 | 436 / 492 | 1.164 / 715 |
| D. Đồng thời | 76,754 / 75,482 | 80,521 / 73,633 | 65,127 / 64,208 | 730 / 678 | 1.136 / 740 |
| S⁻ | 76,854 / 75,425 | 80,450 / 73,584 | 61,120 / 60,120 | 415 / 472 | 1.170 / 720 |
| Toàn bộ X | 77,007 / 75,524 | 80,534 / 73,769 | 62,505 / 61,386 | 429 / 503 | 1.173 / 722 |
| Tráo từ | 76,944 / 75,511 | 80,516 / 73,729 | 61,696 / 60,877 | 427 / 511 | 1.150 / 721 |

**Bằng chứng về vị trí.** Đối với D so với A, phần chung giải thích 2,794 / 2,925 trong tổng +3,203 / +3,316 điểm phần trăm thắng, tương đương **87,25% / 88,22%**. Phần theo từ còn +0,408 [0,258, 0,550] / +0,391 [0,249, 0,538]. B tìm được 394 / 272 trong 437 / 315 lượt D mới trúng nguồn, C tìm được 30 / 20. Với mAP, phần chung là −0,266 / −0,032 và phần theo từ là +0,055 / +0,016. So với C, đối chứng toàn bộ X tăng tỷ lệ thắng 0,137 / 0,071 điểm phần trăm. Chưa thấy ba hướng nén có ưu thế ngoài tiết kiệm lưu trữ.

**Hiệu quả tăng thêm.** So với B1 mạnh 68,460 / 69,887, C hơn 8,561 / 5,626 điểm. So với A, chênh lệch chỉ +0,057 [0,010, 0,120] / +0,014 [−0,088, 0,126] mAP và +0,444 [0,294, 0,584] / +0,423 [0,275, 0,581] điểm phần trăm thắng. C hơn đối chứng tráo từ 0,672 / 0,438 điểm phần trăm thắng. Chênh lệch mAP với tráo từ là +0,076 / +0,001. Đổi từ đúng có tác động nhỏ và nhất quán hơn tới hạng trong lớp.

**Loại ảnh nguồn từng xuất hiện trong pilot khỏi thống kê truy vấn phụ.** Có 10.081 / 9.039 sketch từ 1.799 / 1.518 nguồn còn lại. Gallery dùng để xếp hạng vẫn đầy đủ. C hơn A 0,055 / 0,016 mAP và 0,433 / 0,424 điểm phần trăm thắng. Các nguồn này vẫn cùng lớp và đã xuất hiện trong các phân tích trước. Khoảng 95% lấy mẫu lại theo lớp trên cùng gallery, chưa hiệu chỉnh theo lựa chọn phương pháp.

**Dừng trước TU.** C tăng trung bình hai split +0,0355 mAP so với A, nhưng kém [bản kiểm chứng bằng các từ còn lại](../conditional-name-residual/README.md) 0,0200 điểm. Chênh lệch theo split là +0,022 [−0,064, 0,103] / −0,062 [−0,231, 0,092]. Tất cả điều kiện khác để viết API và đánh giá chuyển giao đều đạt. Không có đủ bằng chứng để kết luận hai phương án khác nhau về mAP. Dù D tìm được thêm tổng cộng 497 ảnh nguồn tính theo lượt truy vấn, mAP thấp hơn A trên hai split. Câu hỏi tiếp theo là [phía nào có thể đổi quyết định từ khi thêm bằng chứng vị trí](side.md).

## Kiểm tra lại

```text
python -m experiments.word_spatial_agreement.verify_condition
python -m experiments.word_spatial_agreement.factors
python -m experiments.word_spatial_agreement.verify_full
```

Mã nguồn pilot ở `ad71e1d`, toàn bộ ở `752c732`. Các [tệp JSON và NPZ](results) chứa mã băm, thứ tự truy vấn, chỉ số sau xếp hạng và điểm ảnh nguồn. Sai lệch tuyệt đối trung bình lớn nhất của AP và P trên các hàng trùng pilot dưới 0,000003 theo thang 0–1. Mọi quyết định đúng nguồn top 10 được lặp lại. Sai số đồng nhất thức xác suất dưới 3 × 10⁻⁷. Không dùng ID nguồn để tạo biểu diễn, tính điểm hoặc quyết định phía cập nhật.
