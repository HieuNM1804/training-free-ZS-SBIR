# Có cần thay toàn bộ query ở lần đọc cuối của sketch?

**Kết quả pilot.** Chỉ thay đổi CLS trong không gian con do 12 ràng buộc xác định, dùng 0,998% / 0,985% bình phương độ dịch chuyển khi thay toàn bộ CLS. mAP thị giác tăng 1,438 / 2,322 điểm so với dùng query cuối nguyên bản trên 49 patch. Thay toàn bộ tăng 1,708 / 2,502. Phương án ràng buộc khôi phục 84,2% / 92,8% của hai mức tăng quan sát. Tuy nhiên mAP khi kết hợp B1 vẫn thấp hơn [bộ lọc cố định](../static-patch-read/README.md). Không qua điều kiện chuyển bước.

## Từ tín hiệu 49 vị trí đến 12 ràng buộc

Trong [phép thử trên sketch](../sketch-contrast-transport/README.md), thay query thay đổi mạnh một hướng u trên lưới 49 patch. Đó là nghịch đảo độ lệch chuẩn trước ln_pre sau khi trừ trung bình theo vị trí rồi đưa về chuẩn 1. Mỗi sketch tự tạo u, khác nhau theo ảnh. Kiểm tra liệu có thể giữ phần lớn truy vấn ngữ cảnh và chỉ sửa thứ CLIP ghi lên hướng này.

Gọi c là CLS cuối sau ln₁ ở block 12. Gọi c₀ là CLS trước transformer đưa qua cùng ln₁. Cả hai đều 768 chiều. Với head h, Kₕ là 49 key gốc, Qₕ và bₕ là trọng số và bias chiếu query, mỗi head có 64 chiều. Đặt lₕ(c) = Kₕ(Qₕc + bₕ)/8. Xác suất trên các patch là softmax của lₕ. Vì tổng u bằng 0, tích uᵀlₕ bằng uᵀlog softmax(lₕ). Đây là một tương phản log xác suất. Hằng số do key bias triệt tiêu và query bias giống nhau ở hai trạng thái.

Mỗi head có một điều kiện uᵀlₕ(c′) = uᵀlₕ(c₀). Xếp các hàng uᵀKₕQₕ thành ma trận A kích thước 12 × 768. Với Δ = c₀ − c, giải đồng thời cả 12 điều kiện.

```text
A(c′ − c) = AΔ
c′ = c + A⁺AΔ
```

A⁺ là giả nghịch đảo Moore–Penrose. Mọi nghiệm khác cộng vào c′ một vector trong kernel của A, vuông góc với A⁺AΔ, nên chỉ tăng bình phương độ dịch chuyển. Các hàng của A phụ thuộc key của chính ảnh. Hạng đo được bằng 12 trên mọi sketch trong hai pilot. Đây là thay đổi tại đầu vào phép chiếu query **sau** ln₁, không giả định c′ phải là đầu ra LayerNorm của một token khác. CLS trên đường B1 và các patch vẫn giữ nguyên. Photo, mốc, từ vựng, β và k giống [bản gốc](../static-patch-read/README.md).

## Đối chứng

| Sketch, 800 / 672 truy vấn | mAP thị giác | mAP kết hợp | Thắng trong lớp khi kết hợp (%) |
|---|---:|---:|---:|
| c, query cuối | 68,011 / 65,952 | 76,894 / 76,043 | 62,607 / 60,662 |
| c₀, thay toàn bộ | 69,718 / 68,455 | 77,124 / 76,355 | 62,418 / 60,703 |
| c′, ràng buộc | 69,449 / 68,274 | 77,077 / 76,290 | 62,522 / 60,799 |
| Chỉ thay phần trong kernel | 68,632 / 66,329 | 76,973 / 76,023 | 62,525 / 60,560 |
| Tráo vị trí u trước khi lập A | 68,876 / 67,312 | 76,990 / 76,233 | 62,562 / 60,648 |
| Dịch trong kernel, dài bằng ‖c′−c‖ | 68,105 / 65,991 | 76,905 / 76,035 | 62,599 / 60,651 |
| Chỉ thay logit theo u | 69,032 / 67,755 | 77,006 / 76,271 | 62,631 / 60,815 |

Phần trong kernel là (I−A⁺A)Δ. Đối chứng cùng độ dài chuẩn hóa vector này trước khi nhân ‖c′−c‖. Phương án chỉ thay logit đặt l′ₕ = lₕ(c) + uuᵀ(lₕ(c₀)−lₕ(c)). Cả phương án này và c′ đều thỏa cùng 12 điều kiện. Nhưng c′ có thể thay đổi cả phần vuông góc với u trong logit của mỗi head, vì nó tác động **trước** ma trận key và dùng một trạng thái chung cho 12 head.

| mAP thị giác của c′ trừ từng đối chứng | Ext-1, khoảng 95% | Ext-2, khoảng 95% |
|---|---:|---:|
| Query cuối | +1,438 [0,615, 2,272] | +2,322 [0,947, 4,206] |
| Thay toàn bộ | −0,269 [−0,627, 0,089] | −0,181 [−0,715, 0,315] |
| Tráo vị trí | +0,573 [0,247, 0,903] | +0,962 [0,399, 1,756] |
| Cùng độ dài trong kernel | +1,344 [0,536, 2,164] | +2,283 [0,938, 4,133] |
| Chỉ thay logit | +0,417 [0,160, 0,667] | +0,519 [0,131, 0,995] |

Với mAP kết hợp, chênh lệch so với thay toàn bộ là −0,047 [−0,159, 0,074] / −0,064 [−0,251, 0,079]. Khoảng chứa 0 chưa xác nhận hai phương án tương đương. Tiêu chí đặt trước yêu cầu hai mAP kết hợp đạt 75, trung bình mAP kết hợp và tỉ lệ thắng mẫu trong lớp cao hơn c₀, đồng thời mAP thị giác trung bình vượt c, hoán vị và đối chứng cùng độ dài. Mức tăng về mAP kết hợp không đạt. Giữ nguyên pilot, không chấm TU.

[Phép chiếu](../../../tf_sbir/contrast_query_constraint.py) · [Tiêu chí](../../../experiments/contrast_query_constraint/study.py) · [Ext-1](results/constraint-pilot-sketchy_1.json) · [Ext-2](results/constraint-pilot-sketchy_2.json)

## Liệu một trục chính bất kỳ có làm được việc tương tự?

Đặt H là phép trừ trung bình trên 49 vị trí, Z là bảng patch đã qua ln₁ của block 12 và Bₕ = HKₕQₕ. So với u, thử vector trái lớn nhất của HZ, gọi là PC1, hoặc vector trái lớn nhất riêng từng Bₕ. Mỗi trường hợp vẫn giải 12 ràng buộc. Kiểm tra cả 12 hàng ngẫu nhiên cố định seed 42. Độ khớp trong bảng là 1 − ‖B(Δ−δ)‖²/‖BΔ‖², ghép cả 12 head, với δ là dịch chuyển của CLS do phép chiếu. Đây là mức giảm sai số tái tạo, có thể âm.

| Hướng dùng lập ràng buộc | Độ khớp (%) | mAP thị giác | mAP kết hợp |
|---|---:|---:|---:|
| u của sketch | 76,37 / 75,68 | 69,449 / 68,274 | 77,077 / 76,290 |
| PC1 của HZ | 75,39 / 74,44 | 69,381 / 68,149 | 77,076 / 76,292 |
| PC1 riêng từng Bₕ | 76,16 / 75,28 | 69,380 / 68,146 | 77,076 / 76,297 |
| PC1 của Bₕ sau khi bỏ thành phần theo u khỏi vector trái | 61,98 / 58,83 | 68,980 / 67,455 | 77,032 / 76,206 |
| Hàng ngẫu nhiên | 2,23 / 1,88 | 68,059 / 66,019 | 76,908 / 76,069 |

Bình phương cosine giữa các hàng ràng buộc tạo bởi u và PC1 của HZ đạt 95,26% / 94,80%. Cosine của hai phép dịch cuối cùng là 0,962 / 0,959. u hơn PC1 về mAP thị giác +0,067 [0,010, 0,126] / +0,125 [0,014, 0,270] nhưng khi kết hợp chỉ còn +0,001 [−0,042, 0,036] / −0,002 [−0,033, 0,024]. Phần lớn hiệu ứng có thể tái tạo bằng hình học của patch cuối.

[Phổ](../../../tf_sbir/contrast_query_spectrum.py) · [Ext-1](results/spectrum-pilot-sketchy_1.json) · [Ext-2](results/spectrum-pilot-sketchy_2.json)

## Phần khác PC1 có mang thông tin riêng?

Với p là PC1 đơn vị, tách u thành p(pᵀu) + r. Giữ nguyên hệ số có dấu pᵀu và độ dài ‖r‖, thay r bằng −r hoặc hướng của u hoán vị sau khi bỏ thành phần theo p rồi nhân lại ‖r‖. Lặp riêng phép này trong 768 kênh trên mỗi hàng uᵀBₕ, dùng pᵀBₕ chuẩn hóa làm hướng đối chiếu. Những điều kiện này khớp góc và độ dài tại **nơi thay đổi**, chưa khớp chiều dài của dịch chuyển CLS sau giả nghịch đảo.

| mAP thị giác dùng u trừ đối chứng | Ext-1, khoảng 95% | Ext-2, khoảng 95% |
|---|---:|---:|
| Đảo dấu r trên lưới | +0,236 [0,088, 0,392] | +0,376 [0,096, 0,755] |
| Thay hướng r trên lưới | +0,091 [0,025, 0,158] | +0,137 [0,012, 0,294] |
| Đảo dấu phần dư của từng hàng | +0,222 [0,083, 0,369] | +0,371 [0,103, 0,736] |
| Thay hướng phần dư của từng hàng | +0,143 [0,060, 0,229] | +0,182 [0,023, 0,377] |
| Chỉ giữ phần dư của hàng | +1,074 [0,401, 1,759] | +1,847 [0,741, 3,409] |

Trong bốn đối chứng khớp góc, mAP thị giác của u đều cao hơn. Khi kết hợp với B1, cả tám khoảng 95% đều chứa 0. Phần dư có tác dụng nhỏ trên đường thị giác. Bằng chứng hiện tại chưa cho thấy lợi thế khi thay thế đầu đọc cố định của hệ thống.

[Phần dư](../../../tf_sbir/contrast_query_residual.py) · [Ext-1](results/residual-pilot-sketchy_1.json) · [Ext-2](results/residual-pilot-sketchy_2.json)

## Đo trên mọi sketch và photo, trước mọi can thiệp xếp hạng

Mỗi ảnh có u, Z, Bₕ và Δ của riêng nó. Lấy trung bình tỉ lệ trên từng head trước khi lấy trung bình theo ảnh. Dùng toàn bộ 14.179 / 12.694 cặp theo thứ tự sketch. Một photo mẫu có thể được vẽ nhiều lần. Mã cũng đo độc lập mọi dòng photo trong hai gallery. Các phép đo này không cần văn bản hay mốc seen.

| Đại lượng (%) | Sketch | Photo mẫu |
|---|---:|---:|
| Bình phương cosine của u với PC1 của HZ | 74,116 / 73,451 | 28,595 / 30,463 |
| Bình phương cosine sau khi nhân Bₕ | 95,210 / 94,740 | 63,178 / 63,416 |
| ‖uᵀBₕ‖² / ‖Bₕ‖²_F | 41,083 / 40,932 | 15,202 / 16,037 |
| (uᵀBₕΔ)² / ‖BₕΔ‖² | 47,911 / 47,206 | 14,207 / 15,515 |

Hiệu ghép cặp ở hàng cuối là +33,705 [31,495, 35,919] / +31,690 [28,534, 34,666] điểm phần trăm, dương ở 25/25 và 21/21 lớp. Sai số tuyệt đối lớn nhất khi tính lại tỉ lệ của sketch với mã độc lập dưới 9 × 10⁻⁷. Phép nhân Bₕ làm hai hướng gần nhau hơn ở cả hai miền. Hai hàng cuối trả lời hai câu hỏi khác nhau. Hàng thứ ba là tỉ số **hai kỳ vọng** với Δ đẳng hướng. Nó chưa phải kỳ vọng của **từng tỉ lệ**.

[Đối chiếu hai miền](../../../experiments/contrast_query_constraint/verify_domains.py) · [Ext-1](results/domains-sketchy_1.json) · [Ext-2](results/domains-sketchy_2.json)

## Nếu hướng dịch chuyển đẳng hướng thì chênh lệch còn bao nhiêu?

Giữ ảnh và toàn bộ patch. Với mỗi ánh xạ M, thay đầu vào bằng một hướng ngẫu nhiên g đẳng hướng. Đo E[(uᵀMg)²/‖Mg‖²]. Vì độ dài g triệt tiêu, dùng Gaussian chuẩn là đủ. Viết MMᵀ chuẩn hóa trace 1 có vector riêng vⱼ và trị riêng λⱼ. Theo [Dürre, Tyler và Vogel, mệnh đề 3](https://arxiv.org/pdf/1512.02863), kỳ vọng bằng ∑ⱼ (uᵀvⱼ)² dⱼ, với

```text
dⱼ = (λⱼ/2) ∫₀^∞ (1+xλⱼ)⁻¹ ∏ₖ (1+xλₖ)⁻¹ᐟ² dx.
```

Đổi x = (t/(1−t))² và dùng Gauss–Legendre 64 nút. Đối chiếu 128 nút mỗi 96 batch. Sai khác và sai số tổng trọng số lớn nhất dưới 1,5 × 10⁻¹⁴ trong các kiểm tra. Dùng NumPy trên CPU của Kaggle cho ma trận đối xứng nhỏ 49 × 49 và chạy CLIP trên T4. Phiên chạy toàn bộ trị riêng bằng CUDA chậm hơn nên đã dừng sau khi kiểm tra chéo. Với hai ảnh đầu mỗi 96 batch, sai khác với CUDA dưới 6 × 10⁻¹⁶. Số liệu đầy đủ đến từ [bản chạy nhanh](../../../experiments/contrast_query_constraint/fast_direction.py).

| Ánh xạ M hoặc thay đổi thực, % | Sketch | Photo mẫu | Hiệu |
|---|---:|---:|---:|
| HZ, bảng patch cuối | 25,676 / 25,563 | 10,439 / 11,185 | 15,237 / 14,378 |
| HKₕ, sau chiếu key | 28,647 / 28,657 | 11,810 / 12,484 | 16,836 / 16,174 |
| Bₕ, sau chiếu query | 30,534 / 30,471 | 12,299 / 12,968 | 18,235 / 17,502 |
| Bₕ diag(γ) H₇₆₈, tính cả gain và điều kiện trung bình kênh bằng 0 | 30,529 / 30,466 | 12,281 / 12,953 | 18,248 / 17,513 |
| BₕΔ, thay đổi thực | 47,911 / 47,206 | 14,206 / 15,515 | 33,705 / 31,690 |

Trong hàng áp chót, γ là gain của ln₁ ở block cuối. Bias triệt tiêu khi lấy hiệu. Đối chứng giữ ràng buộc tuyến tính của LayerNorm nhưng không mô phỏng phân bố CLS thực. Sau khi trừ đối chứng đó, phần chênh còn lại là **15,457 [14,195, 16,782] / 14,177 [12,160, 16,155]** điểm phần trăm, dương ở cả 25 và 21 lớp. Nếu thay kỳ vọng tỉ lệ bằng tỉ số kỳ vọng, ta sẽ đánh giá quá cao phần do hình học riêng của patch. Các hiệu liên tiếp phụ thuộc thứ tự phân tích.

[Công thức](../../../tf_sbir/contrast_direction_law.py) · [Ext-1](results/quadrature-sketchy_1.json) · [Ext-2](results/quadrature-sketchy_2.json)

## Đối chiếu những người vẽ cùng một photo

Dùng [điểm đã chấm độc lập](../sketch-contrast-transport/README.md) trước khi xem nguồn. Với một sketch, lấy đóng góp AP của PΔ trung bình trên hai thứ tự thay PΔ và (I−P)Δ, sau đó trừ đóng góp tương ứng khi hoán vị u. Với mỗi cặp bản vẽ cùng nguồn, lấy đóng góp của bản có tín hiệu cao trừ bản có tín hiệu thấp. Trung bình trên tất cả cặp của từng nguồn rồi trung bình đều trên nguồn. Có 35.852 / 34.488 cặp thuộc 2.499 / 2.100 nguồn có ít nhất hai sketch. Một nguồn ở Ext-1 chỉ có một bản vẽ, vẫn được tính trong mọi chỉ số toàn tập.

| Sắp hai bản vẽ theo | Chênh phần đóng góp AP thị giác trên Ext-1 | Ext-2 |
|---|---:|---:|
| Tỉ lệ thực dọc u | +0,199 [0,101, 0,301] | +0,263 [0,109, 0,434] |
| Bình phương cosine u với PC1 | −0,132 [−0,323, 0,031] | +0,005 [−0,259, 0,275] |
| Tỉ lệ dọc hướng hoán vị | +0,005 [−0,083, 0,101] | −0,021 [−0,137, 0,106] |
| Kỳ vọng có gain LayerNorm | −0,019 [−0,143, 0,101] | +0,044 [−0,135, 0,217] |
| Tỉ lệ thực trừ kỳ vọng có gain | +0,261 [0,143, 0,384] | +0,281 [0,117, 0,452] |

Khi sắp theo tỉ lệ thực, hai bản vẽ khác nhau trung bình 9,02 / 8,96 điểm phần trăm trên tín hiệu. Chênh đóng góp AP kết hợp chỉ +0,049 [0,015, 0,089] / +0,033 [−0,011, 0,081]. Chênh tác dụng của **thay toàn bộ query** lên AP thị giác là −0,090 [−0,294, 0,108] / +0,197 [−0,072, 0,464]. Tín hiệu có thể dự báo vai trò riêng của thành phần được sửa mà chưa dự báo được lợi ích chung. Cùng nguồn giúp kiểm soát nội dung ảnh, vẫn còn khác biệt khả năng vẽ và độ khó. Đo và can thiệp cùng dùng u nên chưa tách hoàn toàn hiệu ứng độ lớn dịch chuyển.

[Phép tính và giả thuyết chính](../../../experiments/contrast_query_constraint/redraw.py)

## Hướng chung hay phản ứng riêng từng ảnh?

Đối chứng đẳng hướng loại cả phần chung của mô hình lẫn phần riêng của ảnh. Để tách hai phần, lấy hiệu query sau phép chiếu Q giữa hai trạng thái của từng photo trong 4.096 mốc seen không nhãn, được gộp thành một ngân hàng cố định. Giữ nguyên u và key của chính ảnh đang đo. Thay hiệu query thực bằng từng hiệu từ ngân hàng, rồi trung bình **các tỉ lệ**. Thử riêng **tỉ lệ khi dùng vector trung bình**. Hai phép này khác nhau vì mẫu số phụ thuộc hướng. Dùng đủ cả 4.096 dòng mốc kể cả trường hợp trùng nội dung đã ghi nhận trong kiểm toán dữ liệu. Giao thức không điều chỉnh điểm hoặc chọn mốc theo truy vấn.

| Thay đổi query | Tỉ lệ ở sketch (%) | Ở photo mẫu (%) | Hiệu (điểm phần trăm) |
|---|---:|---:|---:|
| Đẳng hướng trước gain | 30,529 / 30,466 | 12,281 / 12,953 | 18,248 / 17,513 |
| Trung bình tỉ lệ trên từng mốc | 43,885 / 43,736 | 13,190 / 14,086 | 30,694 / 29,651 |
| Tỉ lệ của vector trung bình m | 48,506 / 48,299 | 13,554 / 14,524 | 34,951 / 33,775 |
| Hiệu thực của từng ảnh | 47,911 / 47,206 | 14,206 / 15,515 | 33,705 / 31,690 |
| Hiệu thực trừ m | 30,308 / 30,084 | 13,663 / 14,765 | 16,645 / 15,319 |
| Hiệu từng mốc trừ m, rồi lấy trung bình tỉ lệ | 32,509 / 32,469 | 12,778 / 13,514 | 19,732 / 18,956 |

Chênh lệch thực 33,705 / 31,690 được tách theo ba đối chứng lồng nhau. Khoảng 18,248 / 17,513 xuất hiện từ hình học khi hướng đẳng hướng. Thay bằng các hướng thật từ photo seen bổ sung 12,446 [11,393, 13,577] / 12,137 [10,971, 13,307]. Khi dùng hiệu riêng của chính ảnh còn tăng **3,011 [1,997, 3,921] / 2,040 [0,520, 3,301]**. Đây là các hiệu ghép cặp, không phải ba nguyên nhân độc lập.

Chỉ dùng m cũng cho chênh lệch lớn hơn thực 1,247 / 2,085 điểm. Sau khi trừ m ở cả hai phía của phép so sánh, chênh lệch theo hiệu riêng từng ảnh **thấp hơn** đối chứng mốc đã trừ m khoảng 3,087 / 3,637 điểm. Không thể coi toàn bộ 14–15 điểm vượt kỳ vọng đẳng hướng là tác dụng đặc thù của từng ảnh. Mốc thuộc miền photo nên phép thử không thể loại riêng mọi đặc điểm chung của miền sketch.

[Thiết kế](../../../experiments/contrast_query_constraint/reference.py) · [Mã tính theo từng hướng](../../../tf_sbir/contrast_reference_direction.py) · [Ext-1](results/reference-sketchy_1.json) · [Ext-2](results/reference-sketchy_2.json)

## Khi nào hướng chung giúp truy hồi?

![Đối chứng trên toàn tập và đóng góp AP trên mẫu thử](directions.png)

Đây là phép đo **xếp hạng** trên 800 / 672 sketch. Ở đầu vào của phép nhân key, gọi q là query cuối, q₀ là query cố định và q̄ là trung bình query cuối trên 4.096 photo seen. Hiệu q₀ − q tách đúng thành m = q₀ − q̄ và e = q̄ − q. Chỉ dùng m cho q + m, vẫn giữ biến thiên riêng của q. Chỉ dùng e đưa query về chính q̄. Dùng cả hai cho q₀. Mỗi ảnh vẫn dùng toàn bộ key và value riêng của nó. Vì vậy m giống nhau trên mọi ảnh có thể tạo bản đồ logit khác nhau.

| Thay đổi trên sketch | mAP thị giác | mAP kết hợp |
|---|---:|---:|
| Giữ q | 68,011 / 65,952 | 76,894 / 76,043 |
| Chỉ thêm m | 69,617 / 68,391 | 77,116 / 76,357 |
| Chỉ thêm e | 68,039 / 65,912 | 76,858 / 76,046 |
| Thêm m và e | 69,718 / 68,455 | 77,124 / 76,355 |

Trung bình hai thứ tự can thiệp, m đóng góp +1,643 [0,616, 2,633] / +2,490 [0,906, 4,378] trên tổng +1,708 / +2,502 điểm mAP thị giác. Phần e còn +0,064 [−0,281, 0,405] / +0,012 [−0,666, 0,766]. m đóng góp +0,244 [−0,065, 0,602] / +0,311 [0,009, 0,652] cho mAP kết hợp. Việc ép mọi ảnh dùng cùng một query q̄ hầu như không đem lại lợi ích trung bình. Khoảng chứa 0 chưa chứng minh e vô ích cho từng ảnh. Trên Ext-2 phần e vẫn tăng tỉ lệ thắng trong lớp 0,238 [0,096, 0,371] điểm phần trăm trên đường thị giác.

Tách riêng logit của m và e sau khi nhân với key đã trừ trung bình. Mỗi phần có một thành phần dọc u và một thành phần vuông góc u. Chấm đủ 16 điều kiện và lấy trung bình 24 thứ tự đưa bốn thành phần vào.

| Đóng góp vào mAP thị giác | Ext-1, khoảng 95% | Ext-2, khoảng 95% |
|---|---:|---:|
| m dọc u | +0,792 [0,223, 1,370] | +1,557 [0,573, 2,756] |
| m vuông góc u | +0,843 [0,257, 1,430] | +0,932 [0,191, 1,705] |
| e dọc u | +0,082 [−0,078, 0,237] | +0,065 [−0,289, 0,463] |
| e vuông góc u | −0,009 [−0,254, 0,235] | −0,051 [−0,382, 0,327] |

Dọc u, đóng góp của m lớn hơn của e **0,710 [0,094, 1,305] / 1,492 [0,514, 2,578]** điểm. Tương tác khiến gộp bốn thành phần sau khi chia theo 24 thứ tự có thể khác cách chia hai phần theo hai thứ tự. Tổng bằng cùng một chênh mAP. Chưa tách được tác dụng của ưu tiên vị trí cố định với tác dụng khi m đọc key mang nội dung riêng của ảnh. Thử nghiệm chẩn đoán này không chọn một trong 16 ô làm phương pháp.

[Mã tách](../../../tf_sbir/contrast_query_factors.py) · [Kế hoạch](../../../experiments/contrast_query_constraint/factors.py) · [Ext-1](results/factors-pilot-sketchy_1.json) · [Ext-2](results/factors-pilot-sketchy_2.json)

## Giới hạn và cách kiểm tra

[Pan và cộng sự](https://arxiv.org/abs/2405.14880) đã phân tích phổ của tương tác query và key. [Is CLIP Cross-Eyed?](https://arxiv.org/html/2604.05971v1) đã dùng attention phân bổ lại trên các patch. Phép chiếu cực tiểu chuẩn và kỳ vọng theo phân bố hướng đều có tiền lệ. Bằng chứng riêng ở đây liên kết ràng buộc trước phép chiếu Q, ảnh hưởng của một hướng chung lấy từ photo seen lên key từng ảnh và tác dụng của nó lên thứ hạng sketch so với photo. Không huấn luyện bộ dự đoán hay xoay ảnh để khớp với một đích biết trước.

CLIP ViT-B/32 đóng băng trên Kaggle T4, seed 42. Không gradient hay tăng cường dữ liệu. Giữ nguyên 17.100 / 12.552 photo và mọi bản trùng, cùng cách chấm mAP@all và P@100 / mAP@200 và P@200. Pilot lấy 32 sketch mỗi lớp. Các khoảng 95% lấy mẫu lại 5.000 lần theo lớp, ghép cặp, chưa hiệu chỉnh nhiều so sánh. Hai split chung bốn lớp. Nghiên cứu trên Sketchy mang tính thăm dò, không dùng TU cho các phép thử này.

```powershell
python -m pytest -q tests/test_contrast_query_constraint.py
python -m experiments.contrast_query_constraint.verify
python -m experiments.contrast_query_constraint.verify_spectrum
python -m experiments.contrast_query_constraint.verify_domains
python -m experiments.contrast_query_constraint.verify_direction
python -m experiments.contrast_query_constraint.verify_residual
python -m experiments.contrast_query_constraint.redraw
python -m experiments.contrast_query_constraint.verify_reference
python -m experiments.contrast_query_constraint.verify_factors
python -m experiments.contrast_query_constraint.figure
```
