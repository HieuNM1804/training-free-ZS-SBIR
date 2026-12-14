# Cùng 49 patch, vì sao sketch trông khác photo từ đầu CLIP?

Nét vẽ tập trung phần lớn năng lượng chi tiết vào ít vị trí. Khi tính tỷ trọng tín hiệu đồng đều trên cả ảnh, sketch và ảnh mẫu chỉ lệch 2,70 và 2,26 điểm phần trăm. Khi lấy trung bình của tỷ trọng từng patch, chênh lệch thành 41,60 và 40,32 điểm. Trên cả hai split, bỏ đóng góp trực tiếp của phần đồng đều ở attention đầu tiên **kéo hai tâm miền gần nhau nhưng làm truy hồi ảnh–ảnh kém đi**.

![Tỷ phần đầu vào, tương quan theo lớp và phần bình phương biên xếp hạng chung](domain-effects.png)

A ghép mỗi sketch với photo mẫu, một photo có thể có nhiều bản vẽ. B so sánh các photo trong cùng lớp theo điểm từ toàn bộ sketch khác lớp. C hiển thị [thành phần chung giữa truy vấn trong bình phương chênh lệch điểm hai ứng viên](../paired-domain-geometry/README.md). Ba phép đo trả lời ba câu khác nhau.

## Tách tín hiệu và trọng số của vị trí

Phân rã [bộ lọc conv1 của ViT-B/32](../../../tf_sbir/patch_input_domain.py) theo từng kênh RGB. Mỗi bộ lọc có một phần hằng bằng trung bình trên 32 × 32 hệ số của kênh đó và phần còn lại có tổng bằng 0. Giữ ảnh gốc và phép chuẩn hóa CLIP. Sau khi trừ trung bình theo chiều đặc trưng của mỗi token, gọi đầu ra hai phần là cᵢ và uᵢ, embedding vị trí là pᵢ. Đây là hai thành phần của bộ lọc học sẵn. Chúng không tách riêng đường nét, texture, màu nền hay danh tính vật thể.

```text
yᵢ = cᵢ + uᵢ + pᵢ       eᵢ = ‖yᵢ‖²      hᵢ = cᵢᵀ yᵢ / eᵢ
P = meanᵢ hᵢ             G = Σᵢ eᵢ hᵢ / Σᵢ eᵢ
P − G = −Covᵢ(eᵢ,hᵢ) / meanᵢ eᵢ
G₀ = Σᵢ ‖cᵢ‖² / Σᵢ (‖cᵢ‖² + ‖uᵢ‖² + ‖pᵢ‖²)
P = G₀ + (G − G₀) + (P − G)
```

Ba tỷ phần chiếu có dấu cộng lại bằng 1. Một tỷ phần riêng lẻ có thể âm. P tương ứng với đo trên token chuẩn hóa khi bỏ qua epsilon, hệ số nhân và độ lệch của LayerNorm. G giữ trọng số năng lượng gốc. G₀ bỏ các tích chéo. Tính từng biểu thức trên một ảnh rồi mới lấy trung bình. [Mã kiểm tra đẳng thức](../../../tf_sbir/patch_energy_allocation.py)

| Trung bình ghép cặp | Ext-1 sketch | Ext-1 mẫu | Ext-2 sketch | Ext-2 mẫu |
|---|---:|---:|---:|---:|
| P (%) | 69,20 | 27,60 | 69,61 | 29,29 |
| G (%) | 16,63 | 13,94 | 16,92 | 14,66 |
| G₀ (%) | 16,61 | 14,02 | 16,90 | 14,73 |
| P − G (điểm phần trăm) | 52,57 | 13,66 | 52,69 | 14,63 |
| Tỷ phần sau hệ số nhân và epsilon thật của ln_pre, trước độ lệch (%) | 56,28 | 19,94 | 56,63 | 21,01 |
| Số vị trí hiệu dụng của chi tiết | 11,83 | 25,78 | 11,70 | 25,07 |
| Căn trung bình bình phương độ lớn chi tiết | 39,32 | 25,33 | 39,69 | 24,70 |

Số vị trí hiệu dụng bằng (Σᵢ ‖uᵢ‖²)² / Σᵢ ‖uᵢ‖⁴. Toàn bộ 49 patch vẫn đi qua mô hình. Phần P − G lệch 38,91 [36,39, 41,20] và 38,06 [34,90, 40,82] điểm phần trăm giữa sketch và mẫu. Phần này chiếm khoảng 93,5% và 94,4% **riêng của chênh lệch P**. Không suy rộng tỷ lệ này sang sai số xếp hạng hay khoảng cách cuối của CLIP. P và P − G cao hơn trên sketch ở 25/25 và 21/21 lớp. Độ lớn chi tiết trung bình theo patch chỉ lệch −0,25 và +0,67. Cách phân bổ chi tiết quan trọng trong phép đo này.

[Phân bổ Ext-1](results/allocation-sketchy_1.json) · [Ext-2](results/allocation-sketchy_2.json)

## Qua attention đầu tiên và đến điểm từng ứng viên

Dùng mẫu số thật của ln_pre và ln_1, tách tuyến tính đóng góp của ba phần và bias vào key, value. Bias của key dịch mọi logit như nhau. Với mỗi head của CLS, gọi s₀ là logit cho chính CLS, sᵏ là thành phần của logit tới patch, π là softmax riêng trên 49 patch, α là softmax trên cả 50 token. Khi đó

```text
log[(1 − α₀)/α₀] = log(49) − s₀ − KL(π || đều)
                 + Σₖ [meanᵢ sᵏᵢ + Σᵢ (πᵢ − 1/49) sᵏᵢ]
```

Sai số lớn nhất của các đẳng thức về token, logit, value, đầu ra và log odds dưới 0,000011. Tính trung bình trên 12 head.

| Đại lượng | Ext-1 sketch / mẫu | Ext-2 sketch / mẫu |
|---|---:|---:|
| Tổng attention CLS dành cho patch | 0,441 / 0,449 | 0,441 / 0,447 |
| Độ lệch chuẩn logit do chi tiết giữa các vị trí | 0,068 / 0,153 | 0,068 / 0,147 |
| Độ lớn tổng value phần đồng đều đã nhân attention, trước phép chiếu đầu ra | 0,369 / 0,146 | 0,370 / 0,155 |

Ứng viên nhận điểm cosine cao trên nhiều truy vấn khác lớp có thể chiếm chỗ của ảnh đúng. Với mỗi photo, tính trung bình điểm này trên tất cả sketch khác lớp. Trừ trung bình theo lớp photo khỏi cả điểm và P của photo rồi tính Pearson trên mọi photo. Với CLS gốc, r = 0,251 / 0,301 và dấu dương ở 23/25 và 20/21 lớp. Với đầu ra patch cuối, r = 0,053 / 0,103. Với B1, r = 0,010 / 0,081. Trung bình đều **chênh lệch r riêng từng lớp** giữa CLS và B1 là 0,226 [0,181, 0,271] và 0,211 [0,152, 0,269] theo cách tính ghép cặp. Các yếu tố như kích thước vật thể và độ phức tạp bối cảnh đều có thể ảnh hưởng tới tương quan.

[Đo trên toàn bộ Ext-1](results/input-sketchy_1.json) · [Ext-2](results/input-sketchy_2.json)

## Bác bỏ giả thuyết chỉ cần bớt phần đồng đều

Chọn cố định 32 sketch mỗi lớp, tổng 800 / 672, đối chiếu với toàn bộ 17.100 / 12.552 photo. Với mỗi token nhận j trong block 1, tính dⱼ = Wₒ [Σᵢ₌₁⁴⁹ αⱼᵢ Vᶜᵢ] sau khi ghép head. Phần chung d⁰ⱼ thay Vᶜᵢ bằng trung bình trên 49 vị trí, giữ nguyên tổng attention riêng từng head. Phần chọn vị trí là dⱼ − d⁰ⱼ. Trừ từng đóng góp tại đầu ra attention rồi chạy lại từ MLP đầu tiên. Ảnh và nhánh residual ban đầu giữ nguyên. Riêng phép thử key chỉ bỏ logit phần đồng đều từ CLS đến patch và tính lại softmax. [Can thiệp](../../../tf_sbir/input_path_intervention.py) · [Sketch](../../../experiments/patch_input_domain/intervene.py) · [Photo](../../../experiments/patch_input_domain/photo.py)

| Đường bỏ khỏi attention | CLIP Ext-1 / Ext-2 | B1 Ext-1 / Ext-2 |
|---|---:|---:|
| Giữ nguyên | 30,198 / 36,110 | 68,133 / 69,699 |
| Sketch, toàn bộ d | 26,032 / 32,495 | 66,267 / 67,620 |
| Sketch, chỉ token nhận CLS | 29,586 / 35,540 | 68,242 / 69,521 |
| Sketch, chỉ token nhận patch | 26,236 / 32,354 | 65,556 / 67,645 |
| Sketch, phần chung | 28,395 / 34,932 | 65,778 / 67,632 |
| Sketch, phần chọn vị trí | 30,298 / 37,895 | 67,563 / 69,379 |
| Sketch, hoán vị chiều d cùng độ lớn | 29,790 / 35,624 | 66,124 / 66,980 |
| Sketch, hướng chi tiết cùng độ lớn | 28,400 / 31,797 | 65,915 / 67,888 |
| Sketch, chỉ key của attention từ CLS | 30,179 / 36,150 | 68,146 / 69,691 |
| Photo, toàn bộ d | 29,243 / 32,946 | 68,025 / 69,620 |
| Photo, phần chung | 29,193 / 32,348 | 68,076 / 69,639 |
| Photo, phần chọn vị trí | 30,512 / 37,090 | 68,092 / 69,652 |
| Photo, hoán vị chiều d cùng độ lớn | 28,218 / 33,925 | 68,224 / 69,678 |

Đây là mAP@all / mAP@200 của pilot. B1 dùng k = 601, β = 30. Bỏ toàn bộ d ở sketch giảm khoảng cách hai tâm ghép mẫu từ 0,5094 xuống 0,4989 và 0,5185 xuống 0,5083. mAP ảnh–ảnh giảm 4,17 [3,14, 5,35] và 3,62 [1,79, 5,65] điểm. Ảnh hưởng mạnh nhất qua các token patch. Bỏ d trên photo còn **tăng** tương quan r từ 0,251 lên 0,314 và từ 0,301 lên 0,368. Như vậy, đường truyền này có thể bù một phần chênh lệch đầu vào. Phần chọn vị trí cho thấy lợi ích khi bỏ trên Ext-2 với CLIP ảnh–ảnh, chưa lặp lại rõ ở Ext-1 hoặc B1. Các đối chứng cùng độ lớn cũng làm B1 giảm. Chưa thể quy riêng mức giảm B1 cho phần đồng đều.

[Sketch Ext-1](results/pilot-sketchy_1.json) · [Ext-2](results/pilot-sketchy_2.json) · [Photo Ext-1](results/photo-sketchy_1.json) · [Ext-2](results/photo-sketchy_2.json)

## Quan hệ với nghiên cứu trước và giới hạn

[PreLayerNorm trong patch embedding](https://arxiv.org/abs/2111.08413) đã phân tích ảnh hưởng của thang màu tới embedding vị trí. [Denoising Vision Transformers](https://arxiv.org/html/2401.02957v1) nghiên cứu nhiễu gắn với vị trí và học bộ khử nhiễu. [Phân rã attention CLIP](https://arxiv.org/html/2310.05916v4) là tiền lệ về đường truyền trực tiếp. [Anti-Oversmoothing](https://arxiv.org/abs/2203.05962) tách tần số theo chuỗi token. Ở đây thành phần hằng nằm trong từng bộ lọc từng kênh. Phần có thể đóng góp là phép giải thích trên cặp sketch–photo, kiểm định thiên lệch xếp hạng và can thiệp riêng đường nhận. Đẳng thức hiệp phương sai là đại số cơ bản.

Hai split Sketchy đã dùng cho khám phá và có bốn lớp chung. 14.179 / 12.694 truy vấn ở phép đo mô tả. Nhãn và ID nguồn dùng cho chọn mẫu chẩn đoán và đo sau khi tính điểm. Hai T4 trên Kaggle, seed 42, inference duy nhất mỗi nhánh, không cập nhật mô hình, không thêm ảnh. Giữ mọi bản sao byte trong gallery. Pilot kiểm định cơ chế, không thay cấu hình đã khóa và không chạy TU. Khoảng 95% lấy mẫu lại 5.000 lần theo lớp, chưa hiệu chỉnh cho lựa chọn và nhiều phép thử.

Từ gốc kho, kiểm tra mã băm, phân rã, thống kê và mAP từ dữ liệu đã lưu. Biểu đồ cần matplotlib.

```powershell
python -m experiments.patch_input_domain.verify
python -m experiments.patch_input_domain.figure
python -m pytest -q tests/test_patch_input_domain.py tests/test_input_path_intervention.py tests/test_patch_energy_allocation.py
```
