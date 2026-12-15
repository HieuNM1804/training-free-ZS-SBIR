# Kiểm chứng từng từ trùng bằng phần còn lại của từ điển

## Từ phép ghép hai nguồn đến thứ hạng cả gallery

[Đổi chéo hai photo cùng lớp](../residual-word-evidence/README.md) cho thấy hai tác động khác nhau. Chuẩn hóa lại sau khi gỡ từ trùng chính giúp chọn đúng phép ghép. Tách ảnh hưởng của độ tập trung và hai hướng trong không gian prompt giúp từng sketch bớt chọn cùng một photo. Tín hiệu này yếu hơn khi so ảnh đúng với đối thủ mạnh khác lớp. Vì thế câu hỏi chính ở đây là khả năng phân biệt **ảnh nguồn** khi vẫn giữ điểm nhận diện lớp. Không dùng C thô của từ đóng góp lớn nhất làm điểm lớp. Giữ cả 601 giả thuyết từ.

Phần nền gồm [cấu hình WG](../static-patch-read/README.md), các prompt cố định, k = 601, β = 10 cho prior cục bộ và β = 30 cho B1, cùng 4.096 photo seen không nhãn. Mỗi ảnh gốc vào CLIP ViT-B/32 đóng băng một lần, không gradient, không tạo góc nhìn khác. Dùng mọi hàng của gallery chuẩn, kể cả trùng. W là tích vô hướng hai phân bố p, y trên từ. G gồm đường text, cosine thị giác và hệ số hiệp phương sai đã khóa. Không sử dụng phần mở rộng cấu trúc trong phép thử này.

### Cơ chế

Khi một sketch và photo cùng ủng hộ từ w, phần còn lại có thể chỉ phản ánh mức tập trung khác nhau hoặc các liên tưởng sẵn có của w trong bộ mã hóa chữ. Gọi xʷ và zʷ là căn bậc hai của hai phân bố sau khi gỡ w rồi chuẩn hóa về tổng một. Đặt Qʷ là phép chiếu bỏ hướng hằng và hai hướng tương đồng với w của hai template, như [mô tả ở phép phân rã](../residual-word-evidence/README.md). Dùng cùng Qʷ cho cả hai miền.

```text
Eʷ = (Qʷxʷ)ᵀ(Qʷzʷ)
rʷ = pʷ yʷ / W
e  = Σ rʷ Eʷ
S  = WG (1 + e) = G Σ pʷ yʷ (1 + Eʷ)
```

Chỉ số trên ký hiệu từ. Nếu một phía không còn khối lượng sau khi gỡ, quy ước phần kiểm chứng của từ đó bằng 0. W = 0 cho điểm 0. Mỗi cặp có một e riêng, không cần ứng viên khác. Phần nhân thêm được xác định trước khi chấm pilot. Với ‖Qʷxʷ‖ và ‖Qʷzʷ‖ không vượt một, Eʷ nằm trong [−1,1]. Trong họ tuyến tính 1 + λEʷ với λ không âm, 1 là hệ số lớn nhất bảo đảm không âm nếu chỉ dựa vào cận này. Đây là một lựa chọn mô hình, không khẳng định tối ưu. Nó giữ dấu của G khi thừa số dương. Hệ số từ vựng là tích vô hướng của các vector ghép khối pʷ[1, Qʷxʷ] và yʷ[1, Qʷzʷ]. Không vì thế mà toàn điểm G nhân hệ số này là một nhân xác định dương.

**Chi phí.** Gọi aʷ = pʷ/√(1−pʷ), bʷ tương tự cho photo và B = √pᵀ√y. Trước khi trừ ba hướng, tổng có trọng số của các mức trùng có điều kiện bằng B Σ aʷbʷ − Σ (aʷ√pʷ)(bʷ√yʷ). Với ba hướng, trừ thêm ba tích vô hướng của tọa độ chiếu có trọng số. Tách riêng từ có khối lượng lớn nhất ở mỗi phía để tránh lấy hiệu hai số gần bằng nhau. Hai cách triển khai xử lý hai từ lớn nhất theo hai thứ tự khác nhau. Chi phí so cặp tuyến tính theo số từ. Chi phí dựng các tọa độ chiếu mỗi ảnh bậc hai theo số từ với bảng prompt cố định. Chỉ lưu các vector dài tuyến tính ở mỗi ảnh.

### Tiền lệ

[Selective Match Kernels](https://avrithis.net/data/pub/pdf/journ/J25.ijcv15.asmk.pdf) đã so đặc trưng dư trong cùng ô từ điển thị giác. [RootSIFT](https://www.robots.ox.ac.uk/~vgg/publications/2012/Arandjelovic12/presentation.pdf) dùng căn xác suất. [DKD](https://arxiv.org/pdf/2203.08679) từng tách các lớp ngoài đích khi huấn luyện. Ở đây mỗi ô là một tên công khai. Dùng chính các tên còn lại để kiểm chứng từng giả thuyết trùng, sau khi tách hai hướng do prompt quyết định. Đây là phần cần kiểm tra thêm về tính mới ngoài các kỹ thuật có sẵn. Những điểm số trên cả hệ thống còn kế thừa nhiều thành phần của WG. Không thể gán toàn bộ chênh lệch so với B1 cho ý tưởng này.

## Các điều kiện đã chốt

[Trước pilot](../../../experiments/conditional_name_residual/study.py) chỉ cấu hình ngoài cả ba hướng được đi tiếp. Dùng 32 truy vấn mỗi lớp và toàn bộ gallery. [Trước lượt đầy đủ](../../../experiments/conditional_name_residual/full.md) chốt quy tắc chuyển bộ. Các ablation dùng cùng W, G và thứ tự ảnh trừ đối chứng G đứng riêng.

| Điều kiện | mAP pilot Ext-1 / Ext-2 | Thắng trong lớp (%) | Ảnh mẫu trong top 10 |
|---|---:|---:|---:|
| WG | 77,124 / 76,355 | 62,418 / 60,703 | 23 / 21 |
| Ngoài cả ba hướng | 77,206 / 76,342 | 62,646 / 60,883 | 24 / 21 |
| Trừ hướng hằng | 77,159 / 76,294 | 62,527 / 60,872 | 23 / 22 |
| Tráo hai hướng prompt | 77,157 / 76,320 | 62,527 / 60,876 | 23 / 22 |
| Tráo tên ở ngữ cảnh photo | 77,110 / 76,304 | 62,381 / 60,677 | 22 / 21 |

Trên pilot, trung bình hai split tăng 0,035 điểm mAP và 0,204 điểm phần trăm thắng trong lớp. Cả hai khoảng 95% theo lớp về thay đổi mAP đều chứa 0. Đây là lý do cần lặp lại trên toàn tập dù số trung bình đã qua bước sàng lọc.
## Toàn bộ Sketchy

Cùng 14.179 / 12.694 sketch và 17.100 / 12.552 hàng photo. Dùng mAP@all và P@100 cho Ext-1, mAP@200 và P@200 cho Ext-2. Thắng trong lớp là xác suất photo mẫu vượt một photo khác cùng lớp, lấy trung bình trên sketch.

| Đổi phần kiểm chứng | mAP | P@K | Thắng trong lớp (%) | Mẫu trong top 10 | Trượt |
|---|---:|---:|---:|---:|---:|
| WG | 76,964 / 75,498 | 80,512 / 73,694 | 61,925 / 60,892 | 417 / 494 | 1.166 / 710 |
| Ngoài ba hướng | 76,999 / 75,575 | 80,598 / 73,790 | 62,189 / 61,074 | 443 / 505 | 1.148 / 708 |
| Dùng đủ 601 từ, trừ hướng hằng | 77,001 / 75,416 | 80,466 / 73,700 | 62,020 / 60,969 | 421 / 487 | 1.155 / 702 |
| Chỉ gỡ từ rồi chuẩn hóa | 77,167 / 75,599 | 80,594 / 73,873 | 61,846 / 60,922 | 441 / 515 | 1.138 / 690 |
| Trừ thêm hướng hằng | 76,962 / 75,530 | 80,552 / 73,743 | 62,117 / 61,028 | 433 / 494 | 1.149 / 708 |
| Tráo hai hướng prompt | 76,961 / 75,530 | 80,550 / 73,742 | 62,118 / 61,026 | 434 / 494 | 1.148 / 708 |
| Tráo tên ở ngữ cảnh photo | 76,947 / 75,473 | 80,508 / 73,664 | 61,902 / 60,885 | 419 / 492 | 1.166 / 713 |
| Đảo dấu e | 76,886 / 75,294 | 80,372 / 73,519 | 61,432 / 60,537 | 412 / 469 | 1.182 / 728 |
| G đứng riêng | 71,981 / 71,437 | 79,533 / 68,789 | 63,991 / 62,289 | 585 / 528 | 702 / 275 |

Trong dòng dùng đủ từ, dùng một hệ số chung cho mọi w bằng tích hai căn phân bố sau khi trừ hướng hằng trên đủ 601 từ. Trong dòng tráo hướng, giữ việc gỡ w và dịch vòng cùng lúc hai hướng prompt trên 600 tọa độ còn lại. Trong dòng tráo tên, giữ xác suất trùng w gốc và dịch vòng 301 vị trí phần ngữ cảnh photo trước khi gỡ w. Các phép tráo này có mục đích khác nhau. Mỗi đối chứng chỉ dùng một phép tráo cố định. Đảo dấu thay 1 + e bằng 1 − e.

**Đối chứng cạnh tranh mạnh.** Nếu chỉ chuẩn hóa sau khi gỡ từng từ, không trừ hướng nào, mAP quan sát được cao hơn phương án chính ở cả hai split và số lượt trượt cũng thấp hơn. Phương án chính có tỷ lệ thắng trong lớp cao hơn ở cả hai. Riêng G cho tỷ lệ thắng trong lớp cao hơn tất cả các phương án nhân thêm W nhưng giảm mAP. Vì vậy không đề xuất thay cấu hình chính bằng một đối chứng đã chọn sau khi xem điểm. Cũng chưa có cơ sở để nói loại hướng prompt là cần thiết để đạt điểm cao theo lớp.

### Điều kiện chuyển bộ và kết quả từ pixel

Trên 10.081 / 9.039 sketch có photo nguồn nằm ngoài pilot, thay đổi trung bình hai split so với WG là +0,061 mAP và +0,250 điểm phần trăm thắng trong lớp. Trong lượt đầy đủ mức tăng tương ứng là +0,055 và +0,223. Số trượt giảm tổng cộng 20 lượt, với 43 lượt được cứu và 23 lượt trúng bị mất. Ảnh nguồn vào top 10 tăng 26 / 11 lượt. Tất cả điều kiện chuyển bộ đều đạt.

Đã lưu [bản khóa trước TU](results/transfer-lock.json) tại commit `41a4d3c9b342`. Bản khóa gồm các checksum hai lượt trên Sketchy, cấu hình, nguồn và mốc B1. Kiểm tra API tính độc lập từ pixel với ảnh đứng một mình, đổi vị trí trong batch và lặp ảnh. Trên Sketchy, hai cách tính có sai khác AP tuyệt đối trung bình dưới 0,000003 trên thang 0–1 và khớp từng truy vấn về trượt và top 10 của photo nguồn. Sai khác AP lớn nhất trên một dòng là 0,000113 / 0,007070 khi làm tròn lên. Dùng API này cho [TU-Berlin](results/pixel-tuberlin.json).

| Tập | mAP | P@K | Δ mAP với B1 mạnh, khoảng 95% | Δ mAP với WG, khoảng 95% |
|---|---:|---:|---:|---:|
| Sketchy Ext-1 | 76,999 | 80,598 | +8,538 [6,028, 11,214] | +0,035 [−0,060, 0,150] |
| Sketchy Ext-2 | 75,575 | 73,790 | +5,688 [2,197, 9,050] | +0,076 [−0,088, 0,261] |
| TU-Berlin | 75,278 | 78,947 | +5,426 [2,963, 8,334] | +0,061 [−0,067, 0,197] |

[Đối chiếu theo truy vấn](comparison.csv) · [Mã tạo bảng](../../../experiments/conditional_name_residual/comparison.py)

**Diễn giải.** Toàn cấu hình đạt 75,950 trung bình không trọng số theo ba giao thức, +6,551 so với B1 mạnh. Riêng kiểm chứng từ đóng góp +0,057 trung bình so với WG. So với [bản cấu trúc](../structure-conditioned-agreement/README.md), chênh lệch trung bình là +0,048. Khoảng 95% theo lớp của cả hai so sánh với phương pháp trước đều chứa 0 trên từng tập. Trên TU số trượt giảm 114 → 109, nhưng B1 mạnh chỉ có 88. Trên Sketchy cấu hình cấu trúc tìm được 604 / 646 nguồn trong top 10, nhiều hơn 443 / 505 ở đây. Không thể tuyên bố vượt trội toàn diện hay coi TU là kiểm định độc lập sau nhiều vòng nghiên cứu. Không dùng TU để điều chỉnh.

So với WG, mức tăng thắng trong lớp từ API là +0,265 [0,088, 0,438] / +0,182 [0,058, 0,300] điểm phần trăm. Lợi ích trên tiêu chí này có bằng chứng rõ hơn thay đổi mAP. So với bản tráo mặt phẳng trên lượt đầy đủ, mức tăng thắng trong lớp là +0,072 [0,024, 0,121] / +0,048 [−0,014, 0,107] điểm phần trăm. Bằng chứng về đóng góp riêng của mặt phẳng prompt yếu hơn ở Ext-2.

### Độ nhạy của điểm trung bình với thành phần lớp

[Phân tích bổ sung](sensitivity.csv) giữ cố định thứ hạng toàn gallery. Lấy mẫu lại 5.000 lần các lớp, dùng cùng số lần xuất hiện cho bốn lớp chung giữa hai split Sketchy, tính lại trung bình truy vấn trong từng giao thức rồi cho ba giao thức trọng số bằng nhau. Hàng chính dùng 42 lớp Sketchy và 30 lớp TU. Khoảng 95% của chênh lệch mAP với B1 mạnh là [4,679, 8,420], với WG là [−0,029, 0,162], với bản cấu trúc là [−0,043, 0,158]. Khi cho sáu lớp có cùng tên ở hai bộ dùng chung trọng số, còn 66 nhóm, kết quả định tính giữ nguyên.

Lần lượt bỏ trọng số của từng lớp khi tính trung bình, mức tăng mAP với WG nằm trong [0,023, 0,069] điểm. Lợi thế quan sát được không phụ thuộc riêng một lớp, nhưng vẫn có thể đổi dấu khi thành phần nhiều lớp cùng thay đổi. Chênh tỷ lệ trượt so với WG là −0,126 [−0,235, −0,027] điểm phần trăm. So với B1 mạnh chênh lệch này là +0,545 [−0,554, 1,536]. Đây là kiểm tra độ nhạy hậu kiểm theo [mã tính](../../../experiments/conditional_name_residual/sensitivity.py), không hiệu chỉnh quá trình phát triển phương pháp và không đo biến thiên nếu đổi gallery. Không có hàng ảnh nào bị xóa khi truy hồi.

## Vì sao hiệu ứng trên hai photo không chuyển hết sang retrieval?

Giữ nguyên quyết định về chuyển bộ. Với cặp gồm ảnh nguồn i và đối thủ j, đặt B = Sᵢ − Sⱼ cho điểm trước can thiệp S = WG, eᵢ và eⱼ là hiệu chỉnh. Biên mới tách chính xác thành

```text
B′ = [1 + (eᵢ + eⱼ)/2] B + [(Sᵢ + Sⱼ)/2] (eᵢ − eⱼ)
```

Thừa số của B dương trên các cặp quan sát được. Chỉ số hạng thứ hai có thể đổi dấu quyết định. Khi ảnh nguồn đang thua và số hạng này dương, đếm một cơ hội sửa. Khi ảnh nguồn đang thắng và số hạng này âm, đếm một nguy cơ mất lượt thắng. Tính nửa điểm khi hòa. Dùng dấu của toàn số hạng vì một phần nhỏ điểm gốc âm. Tính lại mọi cặp source với toàn bộ đối thủ cùng lớp, giữ nguyên bản trùng, lấy trung bình trong mỗi sketch rồi trên sketch. Trong kiểm tra phụ, cho trọng số theo số sketch ứng với từng nguồn, hoặc giữ K đối thủ cùng lớp mạnh nhất theo WG.

| Đo theo sketch | Ext-1 | Ext-2 |
|---|---:|---:|
| Số cặp nguồn với đối thủ cùng lớp | 9.695.866 | 7.651.792 |
| Nguồn đang thua, số hạng thứ hai dương | 16,261% | 15,487% |
| Thực sự sửa được, chia cho mọi cặp trong mỗi truy vấn | 0,960% | 0,891% |
| Nguồn đang thắng, số hạng thứ hai âm | 16,827% | 17,822% |
| Thực sự bị đảo sai, cùng cách chia | 0,695% | 0,709% |
| Lợi ích ròng | +0,265 đpt | +0,182 đpt |

Tỷ số khối lượng được cứu trên cơ hội sửa là 5,90% / 5,76%. Hầu hết trường hợp có tín hiệu đúng hướng vẫn giữ nguyên thứ hạng tương đối. Tỷ lệ nguy cơ biến thành mất lượt thắng là 4,13% / 3,98%. Đây là tỷ số giữa các trung bình. Kết quả về thắng trong lớp không xác định thứ hạng toàn gallery vì đối thủ khác lớp cũng tham gia.

### Tín hiệu này đã có ở đâu?

Đặt L(F) bằng mức tăng tỷ lệ thắng nguồn khi đổi F thành F(1 + e) trên đúng các cặp đó. L(1) so với mốc hòa toàn bộ. Tách thay đổi L(WG) − L(1) bằng cách trung bình hai thứ tự thêm W và G. Đơn vị là điểm phần trăm.

| Điểm ban đầu | Ext-1 | Ext-2 |
|---|---:|---:|
| Hằng số | +11,385 | +8,610 |
| W | +1,327 | +1,227 |
| G | +0,342 | +0,118 |
| WG | +0,265 | +0,182 |

Cả hai thừa số làm thu hẹp lợi ích biên. G giải thích phần lớn hơn trên cả hai split theo phép chia này. G chứa cả cosine thị giác, text và thừa số hiệp phương sai, nên không thể quy riêng cho một nhánh. Đây là phân rã kết quả quyết định theo cặp. Nó không chứng minh G và e chứa cùng thông tin.

**Chọn theo đối thủ mạnh làm đổi dấu.** Tín hiệu e đơn độc thắng 61,385 / 58,610% nếu so với mọi photo cùng lớp. Khi xét riêng 100 / 200 photo cùng lớp mạnh nhất theo WG, tỷ lệ còn 43,458 / 46,103%. Trên chính nhóm này hệ số Bhattacharyya đủ 601 từ đạt 61,045 / 56,930%. Tỷ lệ thắng của WG vẫn tăng 0,621 / 0,400 điểm phần trăm khi bổ sung e. Nhóm này được chọn có điều kiện theo WG, ưu tiên đối thủ mà WG vốn ưa thích. Không suy rộng sang mọi tập ảnh khó. Đây là giới hạn quan trọng của việc chuyển một chẩn đoán hai ảnh thành phương pháp xếp hạng.

[Phép đo biên](../../../tf_sbir/conditional_name_margin.py) · [Kế hoạch](../../../experiments/conditional_name_residual/margin.py) · [Ext-1](results/margin-full-sketchy_1.json) · [Ext-2](results/margin-full-sketchy_2.json)

### Tại sao thứ tự giữa hai tín hiệu lại đảo khi chỉ giữ đối thủ mạnh?

Điểm của mọi sketch với từng photo được cố định trước. Với mỗi sketch, giữ đúng ảnh nguồn, cùng toàn bộ tập photo đối thủ cùng lớp, đổi cách chọn nhóm K đối thủ để tính tỷ lệ thắng. Ở mỗi lượt, ảnh nguồn đang xét không là đối thủ của chính nó. Ảnh còn lại trùng nội dung được giữ nguyên. Khi có đồng hạng ở ngưỡng K, chia đều khối lượng còn lại giữa các hàng hòa. Lấy trung bình trên từng bản vẽ dùng để chọn nhóm rồi trên truy vấn cần chấm. Để so trên cùng đối tượng, bảng dưới dùng 14.178 / 12.694 sketch có cả bản vẽ khác cùng nguồn và bản vẽ nguồn khác trong lớp. Một sketch Ext-1 không có bản vẽ thứ hai. Mọi truy vấn vẫn tham gia kết quả chính.

[Bailey và cộng sự](https://www.microsoft.com/en-us/research/publication/user-variability-and-ir-system-evaluation/) đã cho thấy cách diễn đạt cùng một nhu cầu tìm kiếm có thể đổi kết quả đánh giá. [Nghiên cứu về pooling](https://www.nist.gov/publications/bias-and-limits-pooling-large-collections) xét nhãn đánh giá không đầy đủ. Ở đây nhãn lớp và nguồn đã có, điều thay đổi là đối thủ. Việc dùng quyết định từ truy vấn khác chỉ phục vụ chẩn đoán sau khi chấm.

Gọi B là Bhattacharyya trên đủ 601 từ. U = (Σ√p)(Σ√y)/601 là kỳ vọng nếu tráo tên từ ở một phía. Vì Σ√p dương, **U xếp photo theo duy nhất Σ√y cho mọi sketch**. U không thể phân biệt sketch nào thuộc nguồn nào. Các số là % lần thắng khi mỗi tín hiệu đứng riêng.

| Chọn đối thủ | B | U | B − U | e |
|---|---:|---:|---:|---:|
| Toàn bộ cùng lớp | 53,386 / 54,668 | 47,355 / 48,443 | 59,306 / 58,954 | 61,384 / 58,610 |
| Top K của bản vẽ nguồn khác cùng lớp | 66,251 / 60,493 | 68,624 / 61,405 | 51,587 / 52,084 | 52,135 / 52,329 |
| Top K của bản vẽ khác cùng nguồn | 64,495 / 59,048 | 68,891 / 61,460 | 48,131 / 49,690 | 49,388 / 50,263 |
| Top K của chính bản vẽ | 61,048 / 56,930 | 68,891 / 61,460 | 40,068 / 44,711 | 43,460 / 46,103 |

Chênh tỷ lệ thắng của e so với B chuyển từ +7,998 / +3,942 sang −17,588 / −10,828 điểm phần trăm. Ngay bước dùng quyết định của nguồn khác, chênh lệch đã giảm 22,114 [18,810, 25,520] / 12,106 [8,674, 15,564] điểm, tức 86,43% / 81,97% mức giảm quan sát. Chuyển sang bản vẽ khác cùng nguồn giảm tiếp 0,991 / 0,622, rồi sang chính bản vẽ giảm 2,481 / 2,042. Đây là phân rã theo đúng trình tự đã định, không chứng minh tỷ lệ nhân quả của thiên lệch photo.

So e với B − U trên nhóm cuối, mức chênh đổi thành +3,391 [−0,707, 7,480] / +1,392 [−2,279, 4,890]. Hai khoảng đều chứa 0. Trừ một thành phần chỉ xếp hạng photo đã đủ đổi dấu so sánh điểm trung bình. Không nên coi toàn bộ lợi thế của B trên nhóm này là nhờ thông tin chi tiết vật thể.

[Quy tắc chọn](../../../tf_sbir/name_selection_audit.py) · [Thiết kế](../../../experiments/conditional_name_residual/selection.py) · [Ext-1](results/selection-full-sketchy_1.json) · [Ext-2](results/selection-full-sketchy_2.json)

[Đổi chiều trên cùng cặp có hai ảnh nguồn](direction.md) cho thấy khi cân bằng cả hai chiều, e vượt B 2,540 / 3,236 điểm phần trăm trong nhóm đối thủ mạnh còn có thể đổi vai. Chọn chiều của cặp chiếm 94,92% / 90,77% mức giảm lợi thế khi chuyển từ mọi cặp sang đối thủ mạnh. Kết luận này chỉ áp dụng cho chênh lệch của hai tín hiệu trên tập cặp có thể đổi vai.

## Mã và cách kiểm tra

- [Công thức thí nghiệm](../../../tf_sbir/conditional_name_residual.py) và [API dùng một lần mã hóa](../../../tf_sbir/conditional_name_retrieval.py). Khởi tạo `ConditionalNameRetrieval` theo [cùng thứ tự mốc như API cũ](../static-patch-read/README.md), gọi `encode(images, role)` với `sketch` hoặc `photo`, rồi `scores(sketches, photos)`. Thứ tự cột là thứ tự photo đầu vào.
- [Pilot Ext-1](results/conditional-pilot-sketchy_1.json) · [Pilot Ext-2](results/conditional-pilot-sketchy_2.json) · [Đầy đủ Ext-1](results/conditional-full-sketchy_1.json) · [Đầy đủ Ext-2](results/conditional-full-sketchy_2.json)
- [Chạy lại từ pixel Ext-1](results/pixel-sketchy_1.json) · [Chạy lại từ pixel Ext-2](results/pixel-sketchy_2.json) · [Mã chạy lại](../../../experiments/conditional_name_residual/replay.py)

Dùng Kaggle T4, seed 42. Mỗi metadata ghi checksum mã và tệp số liệu. Trong từng tệp npz, mỗi truy vấn có AP và precision theo evaluator KD-SBIR. Trên Sketchy còn có chỉ số nguồn và chẩn đoán hạng, hòa ở hạng trung bình. Thống kê trượt dùng P bằng 0. Khoảng 95% lấy mẫu lại 5.000 lần theo lớp, chưa hiệu chỉnh thăm dò và nhiều so sánh. Hai split Sketchy có chung 4 lớp. Các kết quả không phải ba phép xác nhận độc lập.

```powershell
python -m pytest tests/test_conditional_name_residual.py tests/test_conditional_name_margin.py tests/test_conditional_name_retrieval.py tests/test_name_selection_audit.py -q
python -m experiments.conditional_name_residual.verify
python -m experiments.conditional_name_residual.verify_full
python -m experiments.conditional_name_residual.verify_margin
python -m experiments.conditional_name_residual.verify_replay
python -m experiments.conditional_name_residual.comparison
python -m experiments.conditional_name_residual.verify_selection
python -m experiments.conditional_name_residual.sensitivity
```
