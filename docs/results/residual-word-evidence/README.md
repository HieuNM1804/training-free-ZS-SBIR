# Sau khi gỡ từ đóng góp mạnh nhất, phần còn lại cho biết gì?

Ở [thử nghiệm bất đồng](../word-disagreement/README.md), khi chỉ nhìn các đối thủ mạnh, lợi thế từ vựng giảm mạnh so với toàn gallery. [Thử nghiệm dùng ngữ cảnh trên mốc seen](../withheld-word-context/README.md) cũng không cho phép quyết định nên giữ từ nào. Ở đây xét trực tiếp từng cặp sketch và photo đích sau khi đã tính điểm khóa. Câu hỏi là các tên phụ có còn thông tin khi cả ảnh đúng và sai cùng được một tên chính ủng hộ hay không.

## Tiền lệ và giới hạn

- [FREEDOM](https://arxiv.org/pdf/2412.03297) truy vấn qua nhiều từ và nghiên cứu gộp sớm hoặc muộn. Ở đây giữ nguyên từ điển, các phân bố và thứ hạng ban đầu.
- [DKD](https://arxiv.org/pdf/2203.08679) tách phân bố ngoài lớp đích trong distillation. [SoftCLIP](https://arxiv.org/pdf/2303.17561) so quan hệ giữa các mẫu âm khi huấn luyện. [SeCo-SBIR](https://arxiv.org/pdf/2608.03120) học prompt và dùng nhất quán dưới biến đổi. Phép đo ở đây dùng hai phân bố trên 601 danh từ công khai của một cặp ảnh, không huấn luyện hay biến đổi ảnh. Từ được giữ lại để làm đối chứng do hai ảnh quyết định, có thể khác tên lớp.
- Hệ số Bhattacharyya giữa hai phân bố đã có trong [RootSIFT](https://www.robots.ox.ac.uk/~vgg/publications/2012/Arandjelovic12/presentation.pdf). Phép đo này cũng khác [thử nghiệm cũ](../../../tf_sbir/distinct_b1_witness.py) loại một thành phần khỏi vector truy vấn B1. Điều cần kiểm tra ở đây là thông tin tăng thêm khi giữ cố định tên đóng góp chính và ghép cặp trong cùng truy vấn.

## Đo trên thứ hạng khóa

Với xác suất sketch p và photo y, đặt W = Σ pᵢyᵢ, chọn w = argmax pᵢyᵢ. Nếu hòa thì dùng thứ tự gốc trong từ điển. Bỏ riêng tọa độ w khỏi cả hai dãy rồi chuẩn hóa mỗi dãy về tổng một. Gọi hai dãy còn lại là a và b. Đo

```text
C   = Σ √(aᵢbᵢ)
C₀  = (Σ √aᵢ)(Σ √bᵢ) / 600
Cₘ  = Σ √(sort(a)ᵢ sort(b)ᵢ)
```

C₀ là kỳ vọng chính xác khi hoán vị đồng đều tên của 600 từ còn lại ở một phía. Nó giữ nguyên các giá trị và độ tập trung. Cₘ là giá trị lớn nhất qua mọi cách gán lại. C − C₀ đo phần vượt kỳ vọng ngẫu nhiên, vẫn có thể phụ thuộc độ tập trung. Chỉ gỡ tọa độ khỏi phép đo, không gỡ photo hoặc từ nào khỏi điểm gốc.

Dùng 32 sketch mỗi lớp theo hash cố định, đủ 17.100 / 12.552 photo. Từ điểm [bộ lọc cố định](../static-patch-read/README.md) trên toàn gallery, lấy K photo đúng mạnh nhất và K photo sai mạnh nhất riêng rẽ. K bằng 100 / 200. Nếu ít hơn K photo đúng, dùng tất cả. Đây là phân tích dùng nhãn sau khi tính điểm. Mỗi ảnh giữ nguyên tiền xử lý, CLIP ViT-B/32, mốc, k và β.

Trong cùng sketch và cùng w, mỗi photo đúng được ghép với photo sai gần nhất ở hai phía của đại lượng kiểm soát. Nội suy tuyến tính giữa hai giá trị C để đối chiếu tại giá trị của photo đúng. Nếu có nhiều bản bằng điểm tại một đầu thì lấy trung bình tất cả, giữ nguyên số lần xuất hiện. Không ngoại suy. Thực hiện riêng cho ba đại lượng.

1. Điểm gốc S = WG trước ánh xạ số học của evaluator.
2. Log odds của pᵥyᵥ/W tại v = w. Đại lượng này đo phần đóng góp của từ mạnh nhất trong toàn bộ W.
3. Log odds của yᵥ tại v = w. Đại lượng này đo độ tự tin của photo ở chính từ đó.

Tính trung bình trên các photo đúng được ghép, sau đó cho mỗi sketch có ghép được trọng số bằng nhau. Hai ảnh sai có thể được dùng lại. Ghép riêng từng đại lượng không đồng nghĩa giữ đồng thời cả ba. Dù đã nội suy, độ dốc phi tuyến trong khoảng ghép rộng vẫn có thể gây lệch. Phép kiểm tra ảnh mẫu dùng tất cả photo cùng lớp còn lại, có hoặc không buộc chung w. Chỉ loại chính chỉ số nguồn khỏi đối thủ, giữ các bản trùng của nó.

[Điều kiện định trước](../../../experiments/residual_word_evidence/study.py) để thử thay đổi thứ hạng lớp là chênh lệch C và C − C₀ đều dương, có ít nhất nửa số sketch được ghép trong từng kiểm tra của cả hai split. Đây là điều kiện mở pilot, chưa phải kiểm định xác nhận độc lập.

## Pilot và quyết định về xếp hạng lớp

| Điều kiện ghép | Sketch đo được, Ext-1 / Ext-2 | ΔC | ΔC₀ | Δ(C − C₀) |
|---|---:|---:|---:|---:|
| Đầu bảng, không ghép | 800 / 672 | +0,07164 / +0,04690 | −0,00015 / +0,00020 | +0,07178 / +0,04670 |
| Cùng w, ghép điểm S | 162 / 392 | +0,04734 / +0,00400 | +0,02385 / −0,00421 | +0,02349 / +0,00821 |
| Cùng w, ghép log odds đóng góp | 457 / 531 | +0,04738 / +0,00161 | −0,05703 / −0,04316 | +0,10441 / +0,04477 |
| Cùng w, ghép log odds photo | 325 / 512 | +0,02107 / −0,01526 | −0,03896 / −0,04628 | +0,06003 / +0,03102 |
| Mẫu so với cả lớp | 800 / 672 | +0,01640 / +0,01600 | −0,00385 / −0,00146 | +0,02025 / +0,01746 |
| Mẫu so với cùng lớp và w | 793 / 666 | +0,01143 / +0,01267 | −0,00522 / −0,00383 | +0,01665 / +0,01650 |

Chênh lệch mang dấu đúng trừ sai, hoặc mẫu trừ photo khác cùng lớp ở hai hàng cuối. Đơn vị là giá trị hệ số. Đây không phải điểm mAP. Mỗi hàng có thể gồm một tập con khác nhau nên không suy ra một mức suy giảm nhân quả giữa các hàng.

**Bác bỏ việc đưa C vào điểm lớp theo kế hoạch này.** Khi ghép theo S, chỉ 20,25% truy vấn ở Ext-1 có hỗ trợ. Khoảng 95% của ΔC là [−0,01854, 0,10375] / [−0,02909, 0,03981]. Khi ghép theo log odds photo, trên Ext-2, chênh lệch âm của C₀ đủ lớn để đổi dấu kết quả thô. Khi đó Δ(C − C₀) = 0,03102 [0,01655, 0,04771]. Không chọn lại đối chứng theo kết quả. Không có thử nghiệm mAP mới với C hoặc lựa chọn trên TU.

**Tín hiệu trong lớp cần đối chứng chặt hơn.** Nếu so ảnh mẫu với photo cùng lớp có cùng w, khoảng 95% của ΔC là [0,00275, 0,01953] / [0,00544, 0,01988]. Khi dùng đủ 601 từ, chênh lệch còn 0,00603 / 0,00638 với hai khoảng đều chứa 0. Điều này có thể do các ảnh được chọn để vẽ vốn dễ nhận diện hơn photo còn lại trong gallery. Đó là lý do làm phép đổi chéo dưới đây.

[Phép tính](../../../tf_sbir/residual_word_evidence.py) · [Ext-1](results/diagnose-pilot-sketchy_1.json) · [Ext-2](results/diagnose-pilot-sketchy_2.json)

## Khi từng photo vừa là đáp án đúng vừa là đối thủ

Chỉ dùng nhãn và chỉ số nguồn **sau** khi chấm bằng cấu hình cũ. Lấy mọi cặp có thứ tự gồm hai sketch cùng lớp của hai photo nguồn khác nhau. Với điểm hᵢⱼ của sketch i và nguồn j, xét

```text
D(h) = (h₁₁ + h₂₂ − h₁₂ − h₂₁) / 2
```

D triệt tiêu mọi thành phần cộng riêng theo sketch hoặc theo photo. Nếu h là tích vô hướng, D bằng nửa tích vô hướng của hiệu hai vector sketch với hiệu hai vector photo. So sánh dấu D để chọn một trong hai phép ghép một đối một. Đo thêm tỉ lệ mỗi sketch chọn đúng nguồn khi quyết định riêng. Hòa tính nửa điểm. Hai tiêu chí có thể khác nhau khi một photo luôn có điểm cao. Đây là chẩn đoán gợi ý từ [phân tích lựa chọn cặp](../paired-angle-factors/README.md) và [Where Compositionality Hides](https://arxiv.org/pdf/2611.30538). Không dùng sketch khác trong thuật toán retrieval.

- Điều kiện **bốn cặp** yêu cầu cùng w đóng góp lớn nhất ở cả bốn ô. Việc đổi chéo hai nguồn giữ nguyên tiêu chí chọn.
- Điều kiện **hai sketch** chỉ yêu cầu hai sketch cùng có một từ đứng đầu. Gỡ từ này ở cả bốn ô, không xét photo để chọn từ hoặc chọn cặp. Hai nhóm có thể giao nhau.
- Đếm lại với cả hai nguồn đều nằm ngoài nhóm nguồn của 32 sketch pilot mỗi lớp. Cách tách theo chỉ số nguồn tránh trùng bản vẽ của cùng photo giữa hai phần. Không lọc theo byte. Các split vẫn dùng lại một số lớp và đã phục vụ nhiều nghiên cứu thăm dò.

### Các từ gần w trong không gian prompt có giải thích được kết quả?

Đặt x = √a, z = √b. C₀ là tích vô hướng sau khi chiếu hai vector lên hướng hằng. Với mỗi template, dùng 601 vector text đơn vị, trừ tâm từ điển, sau đó lấy tích vô hướng của từng từ còn lại với w. Trừ trung bình 600 giá trị. Gọi P là phép chiếu vuông góc lên mặt phẳng sinh bởi hai dãy này. Vector hằng trực giao với cả hai dãy. Đặt U là phép chiếu lên hướng hằng. Tách chính xác

```text
C = xᵀUz + xᵀPz + xᵀ(I − U − P)z
```

Phép tách cũng đúng cho D. Thành phần cuối nằm ngoài hai hướng tương đồng tuyến tính và hướng hằng. Nó vẫn có thể chứa quan hệ ngữ nghĩa phi tuyến, tên gần nghĩa, thông tin nền hoặc thiên lệch vị trí. Không thể gọi đây là thông tin hình dạng thuần túy. [Chuang và cộng sự](https://arxiv.org/pdf/2302.00070) đã dùng phép chiếu để giảm thiên lệch CLIP. [SOP](https://www.mdpi.com/1424-8220/26/5/1621) dùng trực giao trong truy hồi có chỉnh sửa bằng văn bản. Ở đây mặt phẳng được xác định trên trục tên của **hai** template sau khi gỡ cùng một từ, nhằm kiểm tra một giải thích cho chênh lệch trong lớp.

[Điều kiện theo dõi tiếp](../../../experiments/residual_word_evidence/exchange.py) yêu cầu thành phần cuối ghép một đối một trên 50% và vượt hệ số Bhattacharyya đủ 601 từ về cả ghép cặp và quyết định riêng. Kiểm tra trên hai điều kiện chọn cặp, cả tập con loại nguồn pilot lẫn toàn bộ, ở hai split. Đây là phép thử riêng cho nhận diện ảnh nguồn. Không mở lại quyết định về điểm lớp ở pilot.

### Kết quả trên toàn bộ cặp cùng w ở cả bốn ô

Có 4.943.364 / 5.090.542 cặp thỏa điều kiện trong tổng số 8.029.420 / 7.693.378 cặp có thứ tự. Mỗi cặp không thứ tự được xử lý một lần rồi tính cả hai chiều. Các cặp dùng lại sketch và photo. Đơn vị lấy mẫu lại là lớp, không lấy từng cặp làm quan sát độc lập.

| Điểm trong từng ô | Ghép một đối một đúng (%) | Mỗi sketch chọn đúng (%) | Hai sketch chọn cùng photo (%) |
|---|---:|---:|---:|
| Hệ thống khóa WG | 62,694 / 64,063 | 56,718 / 58,361 | 76,768 / 73,220 |
| Chỉ W | 54,594 / 54,929 | 51,499 / 51,977 | 86,511 / 82,381 |
| Bhattacharyya đủ 601 từ | 60,586 / 62,450 | 51,804 / 51,914 | 88,434 / 90,108 |
| Gỡ w, chưa chuẩn hóa | 59,942 / 62,252 | 51,010 / 51,409 | 93,490 / 93,688 |
| Chuẩn hóa lại, C | 62,333 / 64,081 | 52,676 / 53,052 | 86,207 / 85,939 |
| Chỉ C₀ | 51,925 / 53,891 | 50,000 / 50,000 | 100 / 100 |
| C − C₀ | 62,384 / 63,728 | 55,730 / 56,362 | 70,451 / 70,431 |
| Chỉ mặt phẳng của hai prompt | 51,891 / 51,448 | 50,098 / 50,307 | 92,358 / 91,356 |
| Ngoài cả ba hướng | 62,704 / 64,160 | 56,716 / 57,320 | 66,141 / 66,179 |

![Hiệu ứng từng bước so với phương án ngay trước nó](exchange.png)

1. Gỡ w đơn thuần làm giảm tỷ lệ thắng. Chuẩn hóa **sau** khi gỡ mới làm ghép cặp tăng +2,391 [1,546, 3,174] / +1,829 [0,910, 2,329] điểm phần trăm so với chưa chuẩn hóa.
2. Với cùng w, C₀ là tích một hệ số dương theo sketch và một hệ số dương theo photo. Vì thế hai sketch có cùng ưu tiên photo nếu không hòa. Ghép bắt buộc một đối một vẫn có thể hơn ngẫu nhiên vì D là nửa tích hai hiệu hệ số. Trừ C₀ giúp từng sketch tự chọn đúng tăng 3,054 / 3,309 điểm phần trăm dù thay đổi ghép cặp chỉ +0,051 / −0,354.
3. Trên phần đã trừ C₀, loại thêm hai hướng của prompt tăng tỷ lệ tự chọn đúng +0,987 [0,716, 1,274] / +0,958 [0,656, 1,304]. D trung bình của mặt phẳng này **dương**, lớn hơn kỳ vọng của một mặt phẳng đẳng hướng lấy trong 599 chiều đã trừ trung bình. Kỳ vọng của phép chiếu ngẫu nhiên bằng 2/599 lần phép chiếu lên cả không gian đó do bất biến trực giao và vết bằng 2. Hướng có tín hiệu dương vẫn có thể cản quyết định khi ưu tiên chung theo photo quá lớn.
4. Tổng mức tăng tỷ lệ tự chọn đúng so với dùng đủ từ là +4,913 [3,891, 5,832] / +5,406 [3,891, 7,353] điểm phần trăm, dương ở 25/25 và 21/21 lớp. Nhưng so với hệ thống WG, kết quả chỉ gần hòa hoặc thấp hơn. Giảm chọn cùng photo còn tăng tỷ lệ cả hai cùng chọn sai từ 3,979 / 3,032 lên 10,213 / 9,591%. Không suy ra tăng mAP từ các so sánh này.

### Khi thay điều kiện chọn cặp

Chênh lệch dưới đây so phần ngoài ba hướng với Bhattacharyya đủ 601 từ. Tất cả là điểm phần trăm. Hai split dùng chung bốn lớp.

| Chọn cặp | Số cặp | Δ ghép một đối một | Δ chọn riêng |
|---|---:|---:|---:|
| Cùng w ở cả bốn ô, bỏ nguồn pilot khỏi phép đo | 2.492.458 / 2.577.632 | +1,992 / +1,537 | +4,862 / +5,426 |
| Chọn w bằng hai sketch | 2.495.334 / 1.981.250 | +2,053 / +0,903 | +4,127 / +3,326 |
| Chọn bằng hai sketch, bỏ nguồn pilot khỏi phép đo | 1.254.520 / 969.154 | +1,809 / +0,930 | +4,256 / +3,213 |

Các số trung bình đều đạt điều kiện để thử cơ chế cho ảnh nguồn. Khoảng 95% của thay đổi ghép cặp ở hàng cuối là [0,400, 2,972] / [−0,069, 2,159]. Đây là bằng chứng thăm dò. Toàn bộ phân tích dùng 5.000 lần lấy mẫu lại theo lớp, seed 42, chưa hiệu chỉnh nhiều phép thử. Trên phép đo ghép, mỗi lần lấy tỷ số tổng các lớp được lấy mẫu. Mã tính lại điểm WG từ pixel trên T4. Sai lệch AP tuyệt đối trung bình so với điểm khóa dưới 0,000003 trên thang 0–1 cho mỗi split ở lượt đầy đủ. Một số thứ hạng sát nhau vẫn thay đổi do làm tròn. Tập truy vấn trượt khớp từng hàng.

[Phân rã](../../../tf_sbir/residual_word_exchange.py) · [Ext-1](results/exchange-full-sketchy_1.json) · [Ext-2](results/exchange-full-sketchy_2.json) · [Thử nghiệm tiếp trên toàn gallery](../conditional-name-residual/README.md)

```powershell
python -m pytest tests/test_residual_word_evidence.py tests/test_residual_word_exchange.py -q
python -m experiments.residual_word_evidence.verify
python -m experiments.residual_word_evidence.verify_exchange
python -m experiments.residual_word_evidence.figure
```
