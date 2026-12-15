# Có thể đổi cách CLIP gọi tên ảnh khi giữ nguyên hai phép đọc thị giác

**Đính chính về prompt.** [Mã hóa lại đủ 601 tên](../fixed-prefix-routing/README.md) xác nhận bảng đã lưu dùng `a sketch of a {t}.` và `a photo of a {t}.` Các số liệu dưới đây dùng chính bảng đó. Ký hiệu D hoặc draw trong mã cũ chỉ phía sketch.

Một phản chiếu bên trong block cuối của CLIP ViT-B/32 đạt **76,104 / 75,256 / 74,437 mAP**. TU-Berlin còn thiếu 0,563 điểm so với mục tiêu. Bằng chứng rõ nhất là kết quả can thiệp có đối chứng ở cùng độ dịch chuyển. Bằng chứng về lợi ích truy hồi của hướng tự tính từ ảnh còn yếu.

| Cấu hình chấm đủ từng truy vấn | Ext-1 mAP@all / P@100 | Ext-2 mAP@200 / P@200 | TU-Berlin mAP@all / P@100 |
|---|---:|---:|---:|
| B1 + patch + đồng thuận từ + hiệp phương sai | 75,802 / 79,429 | 74,925 / 72,874 | 74,140 / 78,200 |
| Xoay tới hướng CLS, chỉ cập nhật phân bố từ | 75,979 / 79,782 | 75,165 / 73,156 | 74,288 / 78,352 |
| Phản chiếu qua hướng CLS và tính lại B1 | **76,104 / 80,029** | **75,256 / 73,295** | **74,437 / 78,395** |
| Thay đổi mAP của hàng cuối so với hàng đầu | +0,302 | +0,331 | +0,297 |
| Khoảng 95% của thay đổi, bootstrap 5.000 lần theo lớp | [−0,155, +0,789] | [−0,480, +1,316] | [−0,191, +0,774] |
| Số lớp có mAP tăng | 14/25 | 10/21 | 22/30 |

Cả ba khoảng gồm 0. Lớp windmill có chung 598 truy vấn ở hai split. Khi chỉ phân tích các truy vấn còn lại, thay đổi còn +0,172 / −0,063 điểm. Các bảng chính vẫn tính mọi dòng. Ext-1 và Ext-2 có lớp chung, nên mức tăng trên hai split có thể cùng đến từ một nhóm ảnh.

[Ext-1](results/reflection-sketchy_1.json) · [Ext-2](results/reflection-sketchy_2.json) · [TU-Berlin](results/reflection-tuberlin.json) · [Quyết định trước TU](results/reflection-lock.json)

## Mỗi ảnh xoay về đâu

Với từng sketch hoặc photo, gọi **c** là CLS vào block cuối cộng phần tự chú ý CLS→CLS và các bias, **m** là tổng thông điệp có trọng số của 49 vị trí patch sau phép chiếu đầu ra attention. Trước MLP ta có **h = c + m**. Gọi **f** là đầu ra MLP gốc ở h, và **R(x) = LN_post(x) P** với P là ma trận chiếu 768 × 512 của CLIP.

Vấn đề của phép chiếu thẳng theo P là LayerNorm còn trừ trung bình, chia theo độ lệch chuẩn và nhân gain γ. Một dịch chuyển d thỏa dP = 0 vẫn có thể làm R(h + d + f) khác R(h + f). Trong thí nghiệm trên Sketchy, độ lệch L2 cực đại giữa các vector cuối đã chuẩn hóa của đối chứng cũ khi cố định f là 0,0443. Phép thử mới yêu cầu hai đẳng thức cùng đúng trước bước chuẩn hóa cosine.

1. R(h + d) = R(h).
2. R(h + d + f) = R(h + f).

Lập cơ sở trực chuẩn B cho phần vuông góc với vector toàn 1 và 512 cột của diag(γ)P. B có 255 cột. Trong tọa độ B, bỏ tiếp hướng fB. Gọi T(x) là phần còn lại của xB sau phép loại này. Mọi thay đổi trong không gian đó có tổng tọa độ bằng 0 và vuông góc với f. Đặt z = T(h) và a = normalize(T(c)). Phản chiếu dùng

```text
z' = 2 (z · a) a − z
d  = (z' − z) Bᵀ
```

Phần song song a giữ nguyên. Phần vuông góc a đổi dấu. Vì T(c) nằm trên trục a, phần đổi dấu đến từ T(m). Góc thay đổi do chính c, m và f của từng ảnh quyết định. Độ dài z và z' bằng nhau, từ đó cả h và h + f giữ nguyên độ dài và trung bình sau dịch chuyển. Tử số có gain của hai phép đọc cũng bất biến. Sai khác tuyệt đối lớn nhất khi kiểm tra hai đầu ra trên ba bộ cho phản chiếu là 6,68 × 10⁻⁶. [Mã dựng cơ sở](../../../tf_sbir/layernorm_fiber.py) · [Các hướng và cách tính B1](../../../experiments/layernorm_fiber/routes.py)

Sau đó tính lại MLP trên h + d. Mọi thay đổi đầu ra so với trường hợp giữ nguyên f cần đường đi qua MLP. Hai ràng buộc áp dụng cho R trước và sau phép cộng với **f cũ**. Khi tính lại MLP, vector CLIP cuối có thể đổi. Phương pháp dùng một ảnh nguyên gốc, trọng số CLIP đóng băng, không có gradient, không tìm hướng theo ảnh khác trong tập test.

## Từ thay đổi bên trong CLIP tới điểm truy hồi

Truy vấn B1 dùng toàn bộ 601 danh từ Open Images. Prompt của sketch là `a sketch of a {t}.`, của photo là `a photo of a {t}.`. Ảnh sau can thiệp cho phân bố B1 với β = 10 và vector truy vấn text với β = 30. Phần đọc từ cục bộ của sketch xuất phát từ các hướng value gốc, mỗi hướng có trọng số theo mức đóng góp của patch vào thay đổi embedding. Cập nhật log xác suất từ cục bộ bằng 100 lần tích vô hướng giữa thay đổi embedding và từng vector từ. Lấy trung bình hình học với phân bố B1 rồi chuẩn hóa tổng. Phía photo dùng xác suất từ sau can thiệp.

Điểm chung là tích vô hướng hai phân bố từ nhân với trung bình của cosine B1–photo và cosine patch–patch, nhân hệ số exp(−KL) của hai hiệp phương sai trong 16 + 16 tọa độ. Hai cosine dùng biến đổi từ 4.096 photo seen cố định. Nhánh patch giữ cách đọc trực tiếp từ m gốc. Hệ số hiệp phương sai và phép đọc từ cục bộ là phần kế thừa của baseline. [Đọc đặc trưng](../../../experiments/layernorm_fiber/capture.py) · [Hình học](../../../experiments/layernorm_fiber/common.py) · [Xếp hạng](../../../experiments/layernorm_fiber/reflection.py)

## Hướng ẩn mang thông tin lớp hay danh tính ảnh

Trong chẩn đoán, thay hướng bằng hướng từ một ảnh cho trước. Mọi hướng thử dùng cùng độ dài dây cung trên mặt cầu của từng sketch. Đo trực tiếp độ lệch hai phép đọc, sai khác tối đa 4,77 × 10⁻⁶ và sai khác tương đối về độ dài dịch chuyển tối đa 2,09 × 10⁻⁷. Truy hồi dưới đây dùng ảnh cho hướng đã biết, chỉ để kiểm tra cơ chế. Thống kê ghép cặp dùng 14.178 và 12.694 sketch có bản vẽ khác cùng nguồn. Một truy vấn đơn lẻ ở Ext-1 được giữ điểm gốc trong mọi nhánh khi chấm đủ bộ.

| Hướng trong phép đo ghép cặp | Ext-1 | Ext-2 |
|---|---:|---:|
| Gốc | 75,8066 | 74,9253 |
| Chính CLS của ảnh | 75,8316 | 74,9812 |
| Bản vẽ khác cùng photo | 75,9085 | 75,0466 |
| Photo khác lớp | 75,8381 | 74,9454 |
| Photo khác cùng lớp | 75,9854 | 75,2064 |
| Đúng photo nguồn | 75,9879 | 75,2085 |

Giữa photo cùng lớp và khác lớp, chênh mAP là +0,147 [0,047, 0,262] và +0,261 [0,113, 0,425]. Giữa đúng photo và photo khác cùng lớp, chênh chỉ +0,0024 [−0,010, 0,016] và +0,0022 [−0,027, 0,030]. Phép can thiệp cho thấy MLP có thể truyền tín hiệu phân biệt lớp từ những hướng vô hình với cả hai phép đọc trực tiếp. Khả năng khôi phục danh tính instance từ tín hiệu đó còn chưa rõ. [Giao thức và mã ghép](../../../experiments/layernorm_fiber/diagnose.py) · [Ext-1](results/matched-sphere-sketchy_1.json) · [Ext-2](results/matched-sphere-sketchy_2.json)

## Ablation trên Sketchy đầy đủ

| Thay đổi | Ext-1 | Ext-2 |
|---|---:|---:|
| Xoay tới CLS, chỉ chuyển thứ tự từ | 75,842 | 75,024 |
| Xoay tới CLS, chỉ chuyển dãy xác suất đã sắp | 75,932 | 75,074 |
| Xoay tới CLS, chuyển cả hai | 75,979 | 75,165 |
| Như trên, dùng k = 32, β = 10 cho vector B1 theo pilot | 75,944 | 75,170 |
| Phản chiếu, chỉ thay logit từ | 76,062 | 75,212 |
| Phản chiếu, thêm phân bố B1 cập nhật | 76,052 | 75,205 |
| Phản chiếu, thêm cosine cập nhật | 76,119 | 75,257 |
| Phản chiếu, cập nhật cả hai | 76,104 | 75,256 |
| Hướng khác cùng độ dịch chuyển, cập nhật cả hai | 75,955 | 74,961 |
| Ba lần góc tới CLS | 76,093 | 75,233 |
| Ba lần góc, chiều ngược lại | 75,558 | 74,410 |
| Góc cố định 90° trong không gian ẩn | 76,076 | 75,218 |

Hai pilot dùng 32 sketch mỗi lớp, đủ gallery. Cấu hình cập nhật cả hai đứng đầu hai pilot, được kiểm tra trên TU sau khi đạt ngưỡng trên cả hai split đầy đủ và cải thiện trung bình so với cấu hình xoay tới CLS. Biến thể chỉ cập nhật cosine cùng logit từ nhỉnh hơn khi chấm đủ Sketchy. Đây là đối chứng kiểm tra sau lựa chọn. Phép đổi hướng cùng độ dịch chuyển cho chênh lệch với phản chiếu có khoảng tin cậy chứa 0 ở cả hai split. [20 tổ hợp k và β](results/retune-plan.json) · [Ablation góc Ext-1](results/angles-sketchy_1.json) · [Ext-2](results/angles-sketchy_2.json)

## Đóng góp của B1 và nhánh ảnh–ảnh

Chấm 35 cấu hình trên mỗi split đầy đủ với cùng các dòng, thứ tự và mã đánh giá. B1 gốc dùng hàm truy vấn lưu trong báo cáo lịch sử. Hai hàng B1 dùng β = 30, so trực tiếp với CLS photo trước chuẩn hóa bằng mốc. Các hàng kết hợp dùng cosine đối ngẫu của B1. Khi bỏ một cosine, cosine còn lại nhận toàn bộ trọng số. [Mã](../../../experiments/layernorm_fiber/factorial.py) · [Ext-1](results/factorial-sketchy_1.json) · [Ext-2](results/factorial-sketchy_2.json)

| Thành phần tính điểm | Ext-1 gốc | Ext-1 phản chiếu hai phía | Ext-2 gốc | Ext-2 phản chiếu hai phía |
|---|---:|---:|---:|---:|
| CLIP ảnh–ảnh, hai CLS | 30,161 | 30,559 | 36,176 | 35,235 |
| B1, k = 8 | 66,652 | 67,424 | 68,443 | 69,428 |
| B1, k = 601 | 68,460 | 69,302 | 69,887 | 70,954 |
| Chỉ đồng thuận từ | 73,459 | 73,956 | 73,565 | 74,095 |
| B1 đối ngẫu + patch, có KL, bỏ đồng thuận từ | 68,966 | 69,178 | 69,293 | 69,605 |
| Bỏ cosine patch, giữ đồng thuận từ, B1 và KL | 74,156 | 74,798 | 73,669 | 74,398 |
| Bỏ cosine B1, giữ đồng thuận từ, patch và KL | 75,187 | 75,390 | 74,760 | 75,025 |
| Bỏ KL, giữ đồng thuận từ và hai cosine | 75,937 | 76,230 | 74,795 | 75,097 |
| Đầy đủ | 75,802 | 76,104 | 74,925 | 75,256 |

Sau phản chiếu, phần tăng do đồng thuận từ là +6,926 / +5,651, khoảng 95% theo lớp [3,146, 10,536] và [1,627, 10,018]. Thêm cosine patch tăng 1,306 / 0,859, thêm cosine B1 tăng 0,714 / 0,232. Các khoảng của hai phép thêm cosine đều gồm 0. KL làm giảm 0,127 ở Ext-1 và tăng 0,159 ở Ext-2. Cấu hình bỏ KL đơn giản hơn và đạt 75 ở cả hai split. Chưa dùng kết quả ablation này để đổi cấu hình trên TU.

**Phản chiếu từng phía cho tác động khác nhau.** Ở cấu hình đầy đủ, chỉ đổi photo đạt 76,090 / 75,189, chỉ đổi sketch đạt 75,819 / 75,009. Thêm phản chiếu sketch khi photo đã đổi tăng 0,013 / 0,067. Khi đo trực tiếp bằng cosine hai CLS, chỉ đổi sketch làm giảm 1,397 / 1,881 điểm, khoảng 95% theo lớp [−1,903, −0,867] và [−2,624, −1,190]. Chỉ đổi photo tăng 1,426 / 0,582, khoảng [0,405, 2,549] và [−1,004, 2,287]. Đây là các chẩn đoán sau lựa chọn, chưa hiệu chỉnh cho nhiều phép so sánh.

## Do đổi hướng hay do hệ số chuẩn hóa

Trên pilot, giữ nguyên mẫu số của LayerNorm và độ dài trước cosine rồi chỉ thay phần tuyến tính do MLP tạo ra cho 76,179 / 76,027 mAP. Chỉ thay hệ số LayerNorm cho 75,883 / 75,418. Chỉ thay mẫu số cosine cho 75,787 / 75,394. Cả ba cùng thay đổi cho 76,252 / 76,053, so với 75,792 / 75,364 ở đối chứng. Phép tách khôi phục đầu ra trước cosine với sai số tuyệt đối tối đa 5,73 × 10⁻⁶. Những hàng chỉ thay một thành phần dùng để chẩn đoán. [Ext-1](results/radial-sketchy_1.json) · [Ext-2](results/radial-sketchy_2.json)

## Phạm vi novelty

ClearCLIP phân tích residual và FFN ở block cuối cho phân đoạn. Kết quả của họ phụ thuộc vào việc cùng loại residual khi bỏ FFN. TraceCLIP tách đường truyền từ patch vào CLS và dùng nó cho định vị. Geva và cộng sự khảo sát cách MLP tổ hợp các hướng giá trị và sửa dự đoán của đường residual ở mô hình ngôn ngữ. Phần riêng được kiểm chứng ở đây là **giữ đồng thời hai phép đọc đã tính đúng LayerNorm**, rồi thay hướng ở cùng độ dịch chuyển để phân biệt tín hiệu lớp và instance trong truy hồi sketch–photo. Đây là giả thuyết đóng góp cơ chế. Độ ổn định của mức tăng và tính ưu tiên so với toàn bộ prior art vẫn cần thêm bằng chứng cho mục tiêu A*. [ClearCLIP, mục 3.3 và bảng 1](https://arxiv.org/html/2407.12442v1) · [TraceCLIP, phân tích đường truyền và bảng 4](https://arxiv.org/html/2607.26107v1) · [Geva và cộng sự, EMNLP 2021](https://aclanthology.org/2021.emnlp-main.446/)

## Kiểm chứng và phạm vi zero-shot

Chạy trên hai Tesla T4 của Kaggle, seed 42. Cấu hình xoay khóa tại `d720222`. Cấu hình phản chiếu khóa tại `174c764` trước khi chấm TU. Đã quan sát kết quả TU của các phương pháp trước. Các lần đo TU là kiểm tra chuyển bộ lặp lại. Mọi lựa chọn tham số dùng hai split Sketchy thăm dò với trọng số bằng nhau. Nhãn, ID ảnh nguồn và chỉ số ghép cặp chỉ tham gia chấm hoặc chẩn đoán. Bộ mốc cố định có một ảnh trùng byte với dữ liệu test. Gallery có 12 / 47 / 400 dòng trùng sau lần xuất hiện đầu. Tất cả đều được giữ. [Kiểm tra mốc](results-standard-rows/input-audit.json) · [Kiểm tra số dòng và thứ tự](results-standard-rows/original-rows-audit.json)

## Chạy trực tiếp từ một ảnh

[ReflectedRetrieval](../../../tf_sbir/reflected_retrieval.py) nhận ảnh PIL gốc hoặc tensor float đã chuẩn hóa theo CLIP, cần CUDA. Thư mục `baselines/text601_k8_sum` chứa hai bộ hằng số. Tệp `anchors.pt` dùng đúng ngân hàng cũ với SHA-256 `97bc0d4bc1b79c2783c03ff8cb3fa078eacce0954a5c4029b43245a7a587762b`. Có thể dựng các mốc bằng [mã tạo ngân hàng](../../../experiments/fixed_photo_reference/bank.py). Ví dụ dùng một sketch và nhiều photo, giữ nguyên thứ tự đầu vào.

```python
from PIL import Image
from tf_sbir.reflected_retrieval import ReflectedRetrieval

model = ReflectedRetrieval("ViT-B-32.pt", "anchors.pt")
with Image.open("sketch.png") as sketch:
    q = model.encode([sketch], "sketch")
with Image.open("photo1.jpg") as first, Image.open("photo2.jpg") as second:
    g = model.encode([first, second], "photo")
scores = model.scores(q, g)
```

[Lần chạy từ pixel](../../../experiments/layernorm_fiber/independent.py) mã hóa 81.481 đường dẫn riêng trên hai T4. Một đường dẫn dùng chung giữa các split được đọc một lần và đưa về đúng từng dòng ở mỗi split. Từng GPU kiểm tra một ảnh ở mỗi cặp bộ dữ liệu và loại ảnh, so khi chạy một mình, trong batch ban đầu và trong batch có hai bản sao. Độ lệch phần tử lớn nhất là 6,11 × 10⁻⁵. Hai bản sao trong cùng batch khớp với dung sai 10⁻⁶. Kiểm tra này lấy mẫu tám ảnh. Việc chạy lại điểm truy hồi bao phủ mọi truy vấn.

| Lần chạy từ pixel | mAP | Precision | Δ mAP so với bản đã khóa | Truy vấn đổi Precision |
|---|---:|---:|---:|---:|
| [Ext-1](independent/replay-sketchy_1.json) | 76,103809 | 80,028987 | +0,0000002 | 1/14.179 |
| [Ext-2](independent/replay-sketchy_2.json) | 75,256262 | 73,295061 | −0,0000306 | 4/12.694 |
| [TU](independent/replay-tuberlin.json) | 74,436811 | 78,393427 | −0,0000650 | 3/2.130 |

Tính CLS và patch lại từ cùng phép phân rã có sai khác dấu phẩy động với đường tính lưu sẵn. Mức lệch AP lớn nhất của một truy vấn là 0,2223 điểm phần trăm. Hai lần chạy khớp đến ba chữ số thập phân của mAP. Đây là kiểm tra tái lập trên cùng dữ liệu.

Kiểm tra 26 tệp số liệu cùng mã băm, quyết định, thứ tự và số liệu từng truy vấn, sau đó đối chiếu ba lần chạy từ pixel bằng lệnh sau tại thư mục gốc nhánh `research/layernorm-fiber`.

```powershell
python -m experiments.layernorm_fiber.verify
python -m pytest tests/test_layernorm_fiber.py tests/test_visual_patch_nullspace.py -q
```
