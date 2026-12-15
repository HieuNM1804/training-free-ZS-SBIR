# Một photo có phân bố từ tập trung vì đâu?

Trong [phép đổi vai](../conditional-name-residual/direction.md), một tín hiệu chỉ xếp hạng photo đã tạo ra lợi thế lớn khi đối thủ được chọn theo điểm gốc. Gọi y là phân bố trên V = 601 danh từ. Đặt A(y) = Σ√yᵢ / √V. Khi mọi xác suất bằng nhau, A = 1. Khi một từ chiếm toàn bộ xác suất, A = 1/√V. Tín hiệu U bằng A(p)A(y) nên ưu tiên photo có A lớn, bất kể sketch p là gì. Mức tập trung là một tính chất của đầu đọc từ. Không thể suy từ đó rằng một photo ít hoặc nhiều chi tiết thị giác.

[Logit Standardization in Knowledge Distillation](https://arxiv.org/pdf/2403.01427) tách độ lớn logit qua độ lệch chuẩn trong huấn luyện. [Enabling Calibration in the Zero-Shot Inference of Large Vision-Language Models](https://arxiv.org/pdf/2303.12748) học một nhiệt độ từ dữ liệu phụ cho từng mô hình. Ở đây không học hoặc dò nhiệt độ. Mục tiêu là phân biệt tác động của độ trải chung với tác động của thứ tự và khoảng cách giữa những từ có logit cao nhất. Không gán nhãn đúng sai cho từng từ. Không dùng can thiệp này để thay đổi điểm truy hồi.

## Thay ba thành phần, giữ nguyên thứ tự

Gọi z là logit đã sắp từ cao xuống thấp. Với đầu ra hiện có dưới dạng xác suất dương, lấy log cho kết quả tương đương đến một hằng số cộng. Dùng độ lệch chuẩn quần thể σ. Tách

```text
t = σ(z)
r = (z₂:ᵥ − z₂) / σ(z₂:ᵥ)
g = (z₁ − z₂) / σ(z₂:ᵥ)
z′ = t [g, r] / σ([g, r])
```

z′ bằng z trừ z₂. Dãy r bắt đầu ở 0 và không tăng. Với g không âm, mọi phép đổi chéo giữa hai ảnh vẫn giữ thứ tự logit. Ta có thể thay riêng độ trải t, khoảng cách hai từ đầu g tính bằng đơn vị độ lệch chuẩn của 600 từ sau, và hình dạng r của 600 từ sau. Đổi g có thể làm thay đổi giá trị của những khoảng cách khác vì cần giữ t cố định. Đây là cách chọn tọa độ cho phân rã, không phải ba nguyên nhân thống kê độc lập.

Với mỗi cặp i, j, chọn một tập S các yếu tố lấy từ i, còn lại lấy từ j. Gọi f(S) là A sau khi ghép như trên. Tính đủ tám tổ hợp. Mức đóng góp của từng yếu tố là thay đổi khi thêm nó, lấy trung bình sáu thứ tự. Tính riêng cho hai đại lượng.

- Dùng [f(S) − f(Sᶜ)] / 2 để tổng các đóng góp bằng Aᵢ − Aⱼ.
- Dùng sign[f(S) − f(Sᶜ)] / 4 để tổng bằng tỷ lệ thắng trừ 1/2, hòa được nửa điểm. Độ lệch tuyệt đối dưới 10⁻¹³ được coi là hòa trong phép phân rã double.

[Thiết kế trước khi chạy](../../../experiments/name_concentration_origin/study.py) hỏi g có đóng góp quá nửa ở hai phép đo hay không. Phép thứ nhất so mức tăng tỷ lệ thắng của photo nguồn theo U khi đi từ mọi đối thủ cùng lớp đến nhóm mạnh nhất theo WG. Phép thứ hai xét A của sketch trừ A của chính photo nguồn khi cả hai dùng CLS gốc. Kiểm tra dấu ở hai điều kiện cùng template.

## Dữ liệu và cách đo

Giữ nguyên CLIP ViT-B/32, một ảnh gốc, đủ 14.179 / 12.694 sketch và 17.100 / 12.552 hàng photo gồm cả bản trùng. Tính WG trước từ cấu hình đã khóa gồm 4.096 mốc seen. Chỉ sau đó đối chiếu theo lớp, nguồn và các bản vẽ khác như trong [thử nghiệm đổi đối thủ](../conditional-name-residual/README.md). Mỗi cặp photo được tính lại với ba yếu tố từ hai phân bố photo thực tế trong WG. Đo trên cùng 14.178 / 12.694 sketch có đủ điều kiện cho các phép đổi đối thủ. Chỉ số nguồn được dùng để tra lại một phép tính, các hàng gallery vẫn có chỉ số và trọng số riêng.

Phép đo khoảng cách miền dùng mọi sketch. CLS gốc nhân với 601 hướng đã chuẩn hóa của từng template ở thang 100. Bốn điều kiện chéo dùng lại đúng hai bộ vector text có sẵn. Chúng chỉ phục vụ phân tích sau khi có điểm, không tạo thêm prompt hay dùng nhiều template để truy vấn. Hàng cuối xét hai phân bố khác nhau thực tế của WG, gồm bằng chứng cục bộ và prior ở sketch, phản chiếu ở hai phía. Chênh lệch của hàng này trộn cả ảnh hưởng của việc dùng đầu đọc khác nhau.

## Chênh lệch giữa hai miền và giữa các photo

![Phân rã theo ba yếu tố ở hai phép thử](factors.png)

Mỗi ô ở bảng sau là 100 lần hiệu A trung bình, theo thứ tự Ext-1 / Ext-2. Dấu dương nghĩa là phân bố từ của sketch trải đều hơn photo nguồn. Sai số cộng do làm tròn.

| Đầu đọc | Tổng | Độ trải t | Khoảng cách g | Phần còn lại r |
|---|---:|---:|---:|---:|
| CLS gốc, template theo miền | +15,946 / +19,935 | +7,276 / +8,259 | +3,859 / +5,735 | +4,812 / +5,940 |
| CLS gốc, cả hai dùng drawing | +15,496 / +18,776 | +9,524 / +10,135 | +4,233 / +6,110 | +1,739 / +2,531 |
| CLS gốc, cả hai dùng photo | +14,581 / +18,004 | +5,130 / +5,917 | +4,196 / +5,364 | +5,255 / +6,723 |
| CLS gốc, đảo hai template | +14,130 / +16,845 | +7,419 / +7,816 | +4,587 / +5,746 | +2,124 / +3,282 |
| Hai phân bố đã khóa trong WG | +56,639 / +59,643 | +56,870 / +57,445 | +1,461 / +2,737 | −1,692 / −0,539 |

**Hai miền đã lệch ở CLS gốc.** Độ trải logit trung bình ở sketch là 2,054 / 2,050 và ở photo là 2,288 / 2,320. Khoảng cách hai từ đầu theo đơn vị độ lệch chuẩn phần đuôi là 0,580 / 0,524 ở sketch và 0,864 / 0,962 ở photo. Chênh lệch A có khoảng 95% sau nhân 100 là [11,788, 20,042] / [15,204, 24,861]. Dùng chung template vẫn giữ dấu dương với khoảng 95% không chứa 0 trên cả hai split. Điều đó bác bỏ giải thích chỉ dựa vào việc có hai template. Chưa tách riêng tác động của nội dung, tần số ảnh hay độ chính xác nét vẽ.

**Giả thuyết về hai từ đầu không đứng vững.** g chỉ đóng góp 24,20% / 28,77% chênh lệch ở CLS gốc. Phần g trừ một nửa tổng là −4,114 [−5,974, −2,317] / −4,232 [−6,216, −2,175]. Các hệ số khác mang thông tin đáng kể.

**Đầu đọc hiệu quả có thể làm chênh lệch lớn hơn.** A của sketch từ 0,441 / 0,454 lên 0,814 / 0,820 ở WG. A của photo đi từ 0,282 / 0,254 xuống 0,247 / 0,223. Độ trải logit ở sketch giảm còn 0,982 / 0,982. Chênh lệch A của WG chủ yếu nằm ở t. Đây là chênh lệch đầu ra do cả công thức đọc, không thể gán hết cho mô hình gốc.

### Khi chỉ xét đối thủ mạnh

Tỷ lệ U xếp ảnh nguồn cao hơn photo cùng lớp tăng từ 47,355 / 48,443% trên toàn lớp lên 68,891 / 61,460% khi chỉ giữ 100 / 200 đối thủ mạnh nhất theo WG. Đơn vị dưới đây là điểm phần trăm. Từng lượt của U được đối chiếu với [lượt chọn đối thủ trước](../conditional-name-residual/README.md), sai khác dưới 10⁻¹² trên thang 0–1.

| Thành phần của mức tăng | Ext-1 | Ext-2 |
|---|---:|---:|
| Tổng | +21,536 [17,470, 25,494] | +13,017 [9,972, 15,892] |
| t | +3,013 [1,606, 4,456] | +2,388 [1,408, 3,467] |
| g | +11,074 [7,768, 14,674] | +5,838 [3,353, 8,497] |
| r | +7,448 [4,991, 10,018] | +4,790 [2,805, 7,039] |

g chiếm 51,42% / 44,85%. Khoảng 95% của phần g trừ nửa tổng đều chứa 0. Vì vậy không đạt tiêu chí quá nửa ở cả hai split. Trái với chênh lệch sketch và photo trong WG, ở đây g và r cùng quyết định phần lớn mức chênh. Thành phần U chỉ xếp hạng theo photo nên kết quả này không chứng minh động tác gỡ một từ giúp nhận đúng vật thể.

[Phép tách](../../../tf_sbir/name_concentration_origin.py) · [Toàn bộ Ext-1](results/factors-full-sketchy_1.json) · [Toàn bộ Ext-2](results/factors-full-sketchy_2.json)

## Khoảng cách lớn hơn có đi kèm thay đổi thứ hạng?

[SaLS, mục 4.5](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/03461.pdf) dùng cực trị logit của chính mẫu trước thích nghi để chỉnh thang cho bộ phân loại. [Domain-Smoothing Network](https://www.ijcai.org/proceedings/2021/158) học cách giảm khoảng cách miền và dùng bộ nhớ theo lớp. Ở đây đo riêng một độ lệch giữa hai phân bố từ, không đánh đồng nó với khoảng cách giữa hai embedding. Phép thử liên quan tới [đổi thứ tự theo cùng ảnh](../word-order-transfer/README.md) nhưng tách riêng t, g, r và hoán vị tên.

Giữ toàn bộ WG ngoại trừ phân bố của sketch trong W. Mỗi sketch cung cấp hai dãy logit cho cùng 601 danh từ. Dãy thứ nhất lấy từ CLS gốc so với template drawing, dãy thứ hai là log xác suất của đầu đọc sketch trong WG. Với bốn yếu tố có hai lựa chọn, đo tất cả 16 tổ hợp và lấy trung bình qua 24 thứ tự chuyển từ gốc sang đầu đọc WG. Nếu hòa, thứ tự ổn định theo từ điển. Không dùng từ của photo nguồn để dựng bất kỳ dãy nào. Đầu đọc photo, vector B1, nhánh thị giác và hiệp phương sai giữ nguyên nên thay đổi A của sketch cũng là thay đổi của hiệu A giữa sketch và photo nguồn. Không chọn hàng trung gian để chuyển TU.

Dùng hai pilot theo hash cố định, 800 / 672 sketch trên đủ hai gallery. Đầu mút gốc trong can thiệp vẫn dùng các nhánh còn lại của WG. Nó khác B1 mạnh vì chỉ thay riêng một thành phần của hệ thống.

| Thành phần đổi | 100 ΔA | Δ mAP | Δ thắng trong lớp, điểm % |
|---|---:|---:|---:|
| t | +44,998 / +44,427 | +0,079 / +1,182 | +0,591 / +0,112 |
| g | −1,297 / −1,525 | −0,054 / −0,269 | +0,002 / −0,009 |
| r | −6,230 / −6,137 | −0,073 / −0,305 | −0,155 / −0,115 |
| Thứ tự tên | 0 / 0 | +0,608 / +1,053 | −0,391 / −0,225 |
| Tổng | +37,470 / +36,766 | +0,560 / +1,661 | +0,047 / −0,236 |

Theo các trung bình, t tăng cả ba đại lượng ở hai split. Khoảng 95% của đóng góp mAP là [−0,479, 0,634] / [0,317, 2,065]. Với tỷ lệ thắng trong lớp, khoảng là [0,097, 1,112] / [−0,518, 0,582]. Vì vậy mỗi tiêu chí chỉ rõ ở một split. Đóng góp t vượt nửa tổng tăng mAP ở Ext-2, chưa đạt ở Ext-1. Đầu mút mAP thay đổi từ 76,564 / 74,693 lên 77,124 / 76,355. Đồng thời số trượt đổi từ 48 / 34 lên 58 / 35. Có dãy hòa ít nhất hai giá trị ở 37 / 47 sketch gốc và 1 / 5 sketch của WG. Khi chuyển thứ tự cho dãy khác, quy tắc phá hòa có thể ảnh hưởng đến các hàng này.

Thay riêng t ngay ở điểm đầu làm mAP thay đổi −0,220 / +0,756. Khi các yếu tố khác đã ở đầu ra WG, đổi cùng t cho +0,315 / +1,557. Các hiệu ứng phụ thuộc những thành phần được giữ cố định. Không chọn một trong 16 ô làm phương pháp.

[Mã](../../../tf_sbir/name_concentration_intervention.py) · [Kế hoạch](../../../experiments/name_concentration_origin/intervene.py) · [Pilot Ext-1](results/intervene-pilot-sketchy_1.json) · [Pilot Ext-2](results/intervene-pilot-sketchy_2.json)

### Kiểm tra trên toàn bộ hai split

[Trước khi chạy đủ](../../../experiments/name_concentration_origin/full.py) chốt bốn ô. Thay t của sketch từ giá trị gốc sang WG trong khi giữ ba yếu tố kia cùng ở gốc hoặc cùng ở WG. Không chọn ô mới. Ký hiệu H là AP dùng tối đa 200 hạng và F là AP dùng mọi hạng. Chỉ F trên Ext-1 và H trên Ext-2 là điểm chính thức. Sau khi chấm, đếm số ảnh đúng và tổng precision tại các hạng đúng trên cả bảng và trong 200 hạng đầu để kiểm tra nguyên nhân. Dùng cùng biến đổi float32 và quy tắc topk như evaluator. Trên một số điểm hòa, lấy 200 hạng và lấy toàn bộ rồi cắt có thể khác nhau. Phần còn lại được định nghĩa là hiệu hai tổng.

Đặt N là số photo cùng lớp, n là số ảnh đúng trong 200 hạng, R là tổng precision ở mọi hạng đúng, r là tổng trong 200 hạng đầu. Theo cách chấm đã khóa,

```text
F = R/N = r/N + (R − r)/N
H = r/max(1,n) = r/min(N,200) + [H − r/min(N,200)]
```

Dòng đầu cho biết bằng chứng ở đầu bảng và phần còn lại bù nhau đến đâu. Dòng sau kiểm tra liệu lợi ích của H còn giữ khi cố định mẫu số. Hiệu trong ngoặc có thể thay đổi vì cả n lẫn r. Nó đo tác động đổi quy ước mẫu số, không phải một nguyên nhân độc lập với thứ hạng.

| Đổi t khi giữ các yếu tố nào | ΔF Ext-1 | ΔH Ext-1 | ΔF Ext-2 | ΔH Ext-2 |
|---|---:|---:|---:|---:|
| Giữ g, r và thứ tự của CLS gốc | **−0,337** | +1,259 | −0,612 | **+1,114** |
| Giữ g, r và thứ tự của WG | **+0,121** | +1,585 | −0,241 | **+1,713** |

Chỉ hai cột in đậm là thay đổi mAP chính thức. Khi dùng các yếu tố còn lại của WG, độ trải đã khóa nhỏ hơn gốc trên cả 14.179 / 12.694 truy vấn. Với dãy logit không hằng có thứ tự cố định, giảm t làm A tăng. Thật vậy, viết z = t u và Z(t) = Σ exp(t uᵢ). Khi đó log A = log Z(t/2) − ½ log Z(t) − ½ log V. Đạo hàm theo t là nửa hiệu kỳ vọng u dưới hai thang t/2 và t. Kỳ vọng u tăng theo thang vì đạo hàm của nó là phương sai. Do đó độ trải càng nhỏ thì A càng lớn. Kết luận này về A của sketch, không phải về dấu thay đổi mAP.

Ở điều kiện WG, mAP chính thức tăng 0,121 [−0,370, 0,642] / 1,713 [0,826, 2,554] điểm. Trên 10.081 / 9.039 sketch không có photo nguồn trong pilot, mức tăng là 0,081 [−0,413, 0,597] / 1,710 [0,751, 2,589]. Dấu của trung bình phù hợp trên hai split nhưng độ bất định khác nhau rõ rệt. Chênh lệch giữa hai cách giữ g, r, thứ tự là +0,458 [0,047, 0,798] / +0,599 [0,066, 1,121] điểm mAP chính thức. Chỉ riêng việc phân bố trải đều hơn không đủ dự đoán hiệu quả.

| Khi giữ g, r và thứ tự WG | Ext-1 | Ext-2 |
|---|---:|---:|
| Thêm ảnh đúng trong 200 hạng đầu mỗi sketch | +2,684 | +2,211 |
| Δ r/N, điểm phần trăm | +0,603 [0,397, 0,825] | +0,681 [0,321, 1,079] |
| Δ (R − r)/N, điểm phần trăm | −0,481 [−0,876, −0,082] | −0,922 [−1,709, −0,186] |
| Δ r/min(N,200), điểm phần trăm | +1,982 | +1,767 |
| Đổi quy ước mẫu số về H, điểm phần trăm | −0,397 | −0,054 |
| Sketch có H tăng nhưng F giảm | 1.259 | 1.905 |
| Sketch có H giảm nhưng F tăng | 553 | 666 |

**Đầu và phần sau bảng xếp hạng đổi theo hướng trái nhau trên cả hai split.** Lợi thế đầu bảng vẫn dương khi giữ mẫu số cố định. Phần còn lại giảm, có thể bù hết như ở Ext-2. Vì số lượng ảnh đúng ở đuôi cũng đổi, kết quả không chứng minh từng ảnh ở đuôi đều bị đẩy xuống. Trên những sketch cả hai cấu hình đều có ít nhất một ảnh đúng trong 200 hạng, ΔH vẫn là +1,719 / +1,818 điểm.

### Cùng 2.231 truy vấn, khác gallery và cách chấm

Tính chênh lệch hiệu ứng giữa Ext-2 dùng H và Ext-1 dùng F. Tách bằng trung bình hai thứ tự thay bộ ảnh và thay cách chấm. Trên toàn bộ truy vấn, mức chênh +1,592 = +1,709 do thay ngưỡng và −0,117 do thay tập truy vấn cùng gallery. Ba số thuộc điều kiện giữ g, r và thứ tự WG.

Đối chiếu riêng bốn lớp có cùng checksum danh sách sketch theo thứ tự. Trên 2.231 truy vấn này giữ nguyên cả ảnh truy vấn, đổi gallery theo đúng split. Kết quả ΔF / ΔH là +1,095 / +2,420 cho Ext-1 và +0,664 / +2,871 cho Ext-2. Tổng chênh +1,776 tách thành **+1,766 [−0,039, 3,653] do ngưỡng và +0,010 [−0,493, 0,526] do gallery**. Các hiệu ứng có thể triệt tiêu giữa lớp. Chẳng hạn trên Ext-2, mức tăng H là +5,801 ở lớp kéo và +0,344 ở lớp cây. Ở lớp cối xay gió, F giảm 2,297 trong khi H tăng 3,196. Bốn lớp không đủ cho kết luận về mọi gallery. Cách chia hai thứ tự có tính cả tương tác và không phải ước lượng nguyên nhân trong huấn luyện CLIP.

[Kiểm tra](../../../experiments/name_concentration_origin/verify_full.py) · [Tổng precision](../../../experiments/name_concentration_origin/cutoff.py) · [Ext-1](results/spread-full-sketchy_1.json) · [Ext-2](results/spread-full-sketchy_2.json)

## Độ trải nhỏ hơn có phải chỉ do lấy căn?

[Hàm đang dùng](../../../tf_sbir/local_agreement_retrieval.py) lấy căn của xác suất tại mỗi patch trước khi lấy trung bình theo trọng số mᵢ. Đặt L = Σ mᵢ√Pᵢ, với Pᵢ là phân bố từ cục bộ. Ký hiệu Z(x) là phép trừ trung bình trên từ, z là logit gốc đã trừ trung bình, d là thay đổi logit do phản chiếu và b là prior B1. Logit mới đã trừ trung bình z′ thỏa mãn

```text
z′ − z = −z/2 + [Z(log L) − z/2] + Z(d)/2 + Z(log b)/2
```

Hạng đầu là hệ số một nửa của phép căn trong trường hợp mọi patch chỉ lặp lại phân bố gốc. Ngoặc vuông đo hiệu chỉnh cục bộ so với trường hợp đó. Hai phần cuối do phản chiếu và log prior. Nhánh chỉ lấy căn dùng softmax(z/2). Hệ số 1/2 được suy trực tiếp từ công thức, không dò nhiệt độ. Với σ là độ lệch chuẩn và z, z′ có trung bình 0, mỗi số hạng v góp chính xác

```text
mean[(z′ + z) ⊙ v] / [σ(z′) + σ(z)]
```

vào σ(z′) − σ(z). Công thức dùng hiệu hai bình phương. Với A, mAP và tỷ lệ thắng nguồn, dùng trung bình 24 thứ tự thêm bốn số hạng trên cùng hai pilot. Phân rã này khác cách tách t, g, r và thứ tự. Mỗi số hạng có thể đổi đồng thời nhiều đặc tính của dãy.

| Thành phần | Đóng góp vào Δσ | Đóng góp vào 100 ΔA | Δ mAP | Δ thắng trong lớp, điểm % |
|---|---:|---:|---:|---:|
| Một nửa logit gốc bị trừ | −0,997 / −1,003 | +40,423 / +39,562 | −0,072 / +1,019 | +0,407 / +0,005 |
| Hiệu chỉnh patch | −0,205 / −0,206 | +4,009 / +3,966 | +0,541 / +0,570 | −0,280 / −0,224 |
| Dịch do phản chiếu | −0,006 / −0,003 | −0,572 / −0,542 | +0,109 / +0,289 | −0,031 / −0,009 |
| Prior B1 | +0,135 / +0,135 | −6,389 / −6,220 | −0,018 / −0,217 | −0,048 / −0,009 |

Phần một nửa logit giải thích phần lớn mức giảm độ trải và mức tăng A trên cả hai pilot. Riêng mAP, tác động −0,072 [−0,620, 0,497] / +1,019 [0,109, 1,989] cho thấy tiêu chí vượt nửa mức tăng không đạt ở cả hai split cùng lúc. Chỉ áp dụng căn cho phân bố gốc đạt 76,409 / 75,502, so với 76,564 / 74,694 lúc chưa áp dụng. Giữ ba phần còn lại nhưng bỏ hạng −z/2 thì được 77,111 / 75,212. Đưa hạng này trở lại cho 77,124 / 76,355.

**Hàm ý cho tính mới.** Không thể coi toàn bộ mức thay đổi độ trải là thông tin thị giác mới. Một phần rất lớn có thể dựng lại từ xác suất CLS mà không dùng patch riêng. Hiệu chỉnh patch còn có đóng góp mAP dương +0,541 [0,046, 1,092] / +0,570 [−0,061, 1,207], trong khi tỷ lệ thắng nguồn đổi −0,280 [−0,571, −0,017] / −0,224 [−0,658, 0,147]. Cần xem chi tiết nào của patch giúp nhận dạng lớp và chi tiết nào giữ cá thể. Không chọn bỏ một phần của hệ thống chỉ dựa vào dấu ở pilot.

[Mã](../../../tf_sbir/name_concentration_terms.py) · [Kế hoạch](../../../experiments/name_concentration_origin/terms.py) · [Ext-1](results/terms-pilot-sketchy_1.json) · [Ext-2](results/terms-pilot-sketchy_2.json)

## Tái lập và phạm vi kết luận

So sánh các hàng gốc với cùng panel và thứ tự gallery đã lưu. Kiểm tra đẳng thức từng truy vấn, các đầu mút và mã băm. Chạy trên hai T4 Kaggle, seed 42. Các khoảng 95% lấy mẫu lại 5.000 lần theo lớp, chưa hiệu chỉnh việc thăm dò và nhiều phép thử. Phân tích này trên Sketchy. Không chấm TU và không thay đổi cấu hình công bố theo điểm của các ô can thiệp.

Lượt tách phép căn ở commit `5589ac6a` dừng khi in kết quả do dùng nhãn `arm00` thay cho họ khóa `part`. Lượt đó không ghi tệp. Sửa tham chiếu đến danh sách khóa khi in trong `4738007b` và chạy lại cùng kế hoạch trên cả hai split. Không thay đổi logits, điểm hoặc điều kiện kiểm tra.

```powershell
python -m pytest tests/test_name_concentration_origin.py tests/test_name_concentration_intervention.py tests/test_name_concentration_terms.py -q
python -m experiments.name_concentration_origin.verify
python -m experiments.name_concentration_origin.verify_intervene
python -m experiments.name_concentration_origin.verify_full
python -m experiments.name_concentration_origin.cutoff
python -m experiments.name_concentration_origin.verify_terms
python -m experiments.name_concentration_origin.figure
```
