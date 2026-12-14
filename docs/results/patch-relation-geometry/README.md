# Một ảnh mẫu, nhiều photo đúng lớp

**Lưu ý về cách chấm.** Trên Sketchy, một sketch vẽ lại một photo xác định nhưng mAP chuẩn coi mọi photo cùng lớp là đúng. Ở cả hai split, thêm quan hệ giữa các vùng ảnh làm tăng hơn gấp đôi tỷ lệ tìm đúng ảnh mẫu trong top 10 toàn gallery. mAP theo lớp giảm 0,208 và 0,030 điểm. Phép thử này đo hai loại thông tin riêng trong cùng thứ hạng.

| Cùng một truy vấn | Ext-1 mAP@all | Ext-1 ảnh mẫu trong top 10 | Ext-2 mAP@200 | Ext-2 ảnh mẫu trong top 10 |
|---|---:|---:|---:|---:|
| [Phương pháp chính](../local-lexical-agreement/README.md) | 76,348 | 389 / 14.179 | 75,120 | 437 / 12.694 |
| Thêm quan hệ không giải thích được bằng vị trí và độ dời | 76,140 | 1.066 / 14.179 | 75,090 | 991 / 12.694 |

Top 10 toàn gallery xét 17.100 / 12.552 ứng viên, kể cả mọi dòng trùng. Ở bảng phía dưới, **top 10 nội lớp** chỉ đo liệu ảnh mẫu có bị mười photo cùng lớp vượt qua hay không. Cả hai là chỉ số chẩn đoán bổ sung. ID photo dùng để chấm sau khi có ma trận điểm. Vị trí ảnh mẫu dùng điểm trước phép đổi thang của TorchMetrics, chia đôi các trường hợp hòa khi tính thứ hạng trung bình, tính trúng khi hạng trung bình nhỏ hơn 11. mAP và precision chính thức dùng quy ước KD-SBIR.

## Tại sao đo ở block 8?

Trong [phân tích 12 block](../paired-domain-geometry/README.md), trung bình 49 patch sau block 8 cho tỷ lệ ghép đúng hai cặp trong cùng lớp là 79,94% / 81,67%, cao hơn CLS gốc 71,43% / 72,54%. Tuy nhiên, khi cho hai sketch tự chọn, chúng cùng chọn một photo ở 87,86% / 87,09% số cặp. Phần chênh lệch điểm chung cho mọi sketch đạt 95,38% / 95,77% tổng bình phương chênh lệch. Phép đọc này có tín hiệu phân biệt nhưng ưu tiên một số photo trên gần như mọi truy vấn. Block 8 được chọn sau thăm dò trên Sketchy. Thí nghiệm giữ một block duy nhất cho đặc trưng cấu trúc.

[Splice](https://arxiv.org/pdf/2311.12193) dùng tương đồng nội ảnh của key ViT để giữ cấu trúc khi thay diện mạo. [Denoising Vision Transformers](https://arxiv.org/html/2401.02957v1) cho thấy thông tin vị trí có thể gây nhiễu và học một bộ khử nhiễu. [U-centering](https://arxiv.org/abs/1310.2926) loại thành phần cộng theo từng đối tượng của một ma trận khoảng cách. [CKA và RSA](https://proceedings.mlr.press/v285/williams24a.html) liên hệ phép so Gram với các khoảng cách đã trừ trung bình. Phần cần kiểm chứng ở đây là tách riêng hiệu ứng mỗi vị trí và quan hệ lặp theo độ dời, sau đó hỏi phần nào có ích khi cần đúng vật thể, phần nào còn có ích nếu chỉ cần đúng lớp.

## Phép tách trên một ảnh

Dùng 49 vector patch đầu ra block 8, trừ trung bình tọa độ của từng vector. Lập vector d có 1.176 phần tử là khoảng cách Euclid bình phương với mọi cặp vị trí i < j. Phép đọc d bất biến khi cộng cùng một vector vào mọi patch sau khi trừ trung bình tọa độ. Nó cũng bất biến với phép biến đổi trực giao chung trên không gian đã trừ trung bình.

Mỗi cạnh (i,j) có một dòng của A với số 1 ở hai vị trí đầu mút, và một dòng của B đánh dấu độ dời hai chiều giữa chúng, không phân biệt hai chiều ngược nhau. Có 49 cột vị trí và 84 độ dời. Đặt P là phép chiếu trực giao lên các cột của A, T là phép chiếu lên các cột của (I−P)B. Hạng của T là 83 vì thành phần hằng đã nằm trong A.

~~~text
s = (I−P)d                 Bỏ hiệu ứng riêng từng vị trí
l = T s                    Phần giải thích được bởi độ dời
r = s − l                  Quan hệ còn lại
d = P d + l + r            Ba phần vuông góc
~~~

r bất biến nếu cộng aᵢ + aⱼ + b(độ dời) vào dᵢⱼ, kể cả khi các giá trị này tùy từng ảnh. P và T chỉ phụ thuộc lưới 7×7. Không cần ước lượng từ gallery. Phép thử dùng vector đơn vị của r. Đối chứng xáo trộn dùng đúng một hoán vị chỉ số tọa độ lưới với seed 42 khi lập B. Ảnh, patch, A và số chiều loại bỏ đều giữ nguyên. Đây là phép thử về quan hệ không gian. Không khẳng định r chỉ chứa hình dạng, vì màu, bối cảnh và thông tin từ các block trước có thể vẫn tạo ra r.

[Công thức](../../../tf_sbir/patch_relation_geometry.py) · [Kiểm tra bất biến và U-centering](../../../tests/test_patch_relation_geometry.py) · [Mã đo](../../../experiments/patch_relation_geometry/study.py)

| Vector so bằng cosine | Top 10 nội lớp Ext-1 / Ext-2 (%) | Đúng lớp ở hạng 1 Ext-1 / Ext-2 (%) |
|---|---:|---:|
| B1 mạnh k = 601, β = 30 | 4,25 / 4,53 | 75,04 / 69,76 |
| Trung bình patch block 8 | 1,11 / 0,77 | 6,73 / 14,27 |
| Gram đã trừ trung bình, CKA | 13,72 / 14,20 | 12,76 / 13,27 |
| Khoảng cách d | 13,82 / 15,04 | 14,55 / 14,09 |
| Chỉ bỏ vị trí, s | 13,16 / 13,82 | 12,44 / 12,86 |
| Chỉ hiệu ứng vị trí, Pd | 10,18 / 11,93 | 12,14 / 12,44 |
| Chỉ phần độ dời, l | 6,97 / 7,94 | 8,22 / 10,01 |
| Bỏ cả hai, lưới xáo trộn | 13,09 / 13,80 | 12,39 / 12,98 |
| Bỏ cả hai, đúng lưới, r | **14,30 / 15,50** | 12,51 / 13,38 |

Ở top 10 nội lớp, r hơn lưới xáo trộn **1,21 [0,76, 1,67] / 1,69 [1,18, 2,26]** điểm phần trăm. So với CKA, tăng 0,59 [0,08, 1,07] / 1,30 [0,59, 2,10]. So với d chưa khử, tăng 0,49 [−0,46, 1,50] / 0,46 [−0,90, 1,86]. Khoảng cuối gồm 0 ở cả hai tập. Phần lớn lợi ích so với vector trung bình đã xuất hiện khi giữ ma trận khoảng cách. Hiệu ứng của T phụ thuộc tiêu chí. CKA có tỷ lệ ghép đúng hai cặp cùng lớp 86,27% / 85,75%, cao hơn 84,63% / 83,99% của r.

[Ext-1](results/structure-sketchy_1.json) · [Ext-2](results/structure-sketchy_2.json)

## Cấu trúc có bổ sung thông tin cho B1 không?

Giả thuyết đầu tiên xem cấu trúc chuẩn hóa z như trung bình của quan sát Gaussian riêng với hiệp phương sai đơn vị, độc lập với các nguồn bằng chứng đã có. KL của hai Gaussian này bằng 1−z₁·z₂. Dùng cùng quy tắc exp(−KL) của nhánh cục bộ nên điểm mới là S exp(z₁·z₂−1). Đây là giả định cần kiểm tra. Không ước lượng hoặc dò hệ số. Riêng B1 giữ k = 601, β = 30. Nhánh cục bộ giữ cấu hình đã khóa, kể cả β = 10 cho phân bố từ và β = 30 cho vector text. Bảng dưới dùng điểm từ lần chạy cùng nhau để đối chiếu.

| Cấu hình | mAP Ext-1 / Ext-2 | Top 10 nội lớp (%) | Số truy vấn trượt theo lớp |
|---|---:|---:|---:|
| B1 mạnh | 68,460 / 69,887 | 4,25 / 4,53 | 1.075 / 691 |
| B1 và CKA | 67,870 / 69,323 | 11,38 / 11,64 | 941 / 520 |
| B1 và r trên lưới tráo | 67,443 / 68,995 | 11,88 / 12,23 | 895 / 491 |
| B1 và r | 66,808 / 68,724 | 13,63 / 13,91 | 869 / 464 |
| Cục bộ | 76,348 / 75,120 | 3,86 / 4,58 | 1.151 / 726 |
| Cục bộ và CKA | 76,309 / 75,135 | 7,74 / 8,23 | 1.120 / 678 |
| Cục bộ và r trên lưới tráo | 76,250 / 75,111 | 8,10 / 8,62 | 1.109 / 666 |
| Cục bộ và r | **76,140 / 75,090** | **9,40 / 9,92** | **1.087 / 660** |

Trượt nghĩa là không có ảnh cùng lớp trong top 100 / 200 theo giao thức. Trên nền cục bộ, r tăng top 10 nội lớp 5,54 [4,08, 7,13] / 5,34 [3,77, 7,08] điểm phần trăm. Mức tăng vượt đối chứng tráo vị trí 1,30 [0,88, 1,77] / 1,30 [0,91, 1,73] và vượt CKA 1,66 [1,21, 2,14] / 1,69 [1,20, 2,22]. mAP theo lớp thay đổi −0,208 [−0,303, −0,115] / −0,030 [−0,355, 0,270]. Đối chứng trực tiếp bác bỏ việc quy toàn bộ chênh lệch so với B1 cho nhánh cấu trúc.

[Thí nghiệm nhân tử độc lập](../../../experiments/patch_relation_geometry/cross.py) · [Ext-1](results/cross-sketchy_1.json) · [Ext-2](results/cross-sketchy_2.json)

## Khi nào có thể bỏ qua bố cục cụ thể?

Theo [phép tách tổng bình phương chênh lệch điểm](../paired-domain-geometry/README.md), phần biến thiên giữa các lớp chiếm 22,08% / 17,31% ở l, so với 4,53% / 4,80% ở r. Để kiểm tra việc giữ quan hệ độ dời mà không buộc hai ảnh trùng bố cục, đặt u = s/‖s‖ và V là cơ sở trực chuẩn của T. Dùng vector đơn vị

~~~text
φ(u) = [Vᵀu, ‖(I−T)u‖]
~~~

Đây là biểu diễn 84 chiều. Tích vô hướng hai vector φ bằng tích vô hướng lớn nhất giữa hai u khi cho phép biến đổi trực giao tùy ý trên phần bù của T. Bất đẳng thức Cauchy–Schwarz cho cận trên. Phản chiếu Householder đưa hai hướng phần dư về trùng nhau đạt cận đó. Chỉ cần tính riêng φ cho từng ảnh. Không tìm phép biến đổi theo ảnh test. Một phép trực giao tổng quát ở đây rộng hơn thay đổi bố cục vật lý.

| Trên cùng nền cục bộ | mAP Ext-1 / Ext-2 | Top 10 nội lớp (%) |
|---|---:|---:|
| Đầy đủ s chuẩn hóa | 76,254 / 75,109 | 8,11 / 8,67 |
| Chỉ hướng l chuẩn hóa | 76,176 / 75,099 | 5,99 / 6,63 |
| φ với lưới tráo | 76,352 / 75,133 | 4,27 / 4,84 |
| φ đúng lưới | 76,262 / 75,173 | 5,13 / 5,70 |

Trung bình mAP hai split của φ kém nền cục bộ 0,016 điểm và kém đối chứng tráo 0,025 điểm. Kết quả không đạt tiêu chí chuyển TU đã ghi ở commit 6f3cb3c. Lượng thông tin phân biệt lớp ở một thành phần riêng chưa cho biết nó có bổ sung cho mô hình đã có hay không.

[Phép chiếu](../../../tf_sbir/displacement_quotient.py) · [Kiểm chứng cận](../../../tests/test_displacement_quotient.py) · [Ext-1](results/quotient-sketchy_1.json) · [Ext-2](results/quotient-sketchy_2.json)

## Tách đặc điểm riêng của bản vẽ và đặc điểm chung của vật thể

Giữ nguyên điểm cục bộ của truy vấn. Sau khi chấm xong, hoán vị riêng điểm cấu trúc theo một phép ghép cố định với seed 42. Đánh giá lại trên ảnh mẫu gốc của từng truy vấn. Có một sketch trên Ext-1 không có bản vẽ khác cùng nguồn, nên dòng này giữ nguyên ở cả ba đối chứng hoán vị. Dùng tất cả truy vấn và mọi dòng gallery. Cơ chế triển khai chỉ dùng đúng một sketch. Cả ba hàng cuối sau đây đều là chẩn đoán cần ID thực, không dùng trong suy luận.

| Nguồn của quan hệ r | mAP Ext-1 / Ext-2 | Đúng ảnh mẫu ở hạng 1 toàn gallery (%) | Đúng ảnh mẫu trong top 10 toàn gallery (%) |
|---|---:|---:|---:|
| Chưa có hệ số cấu trúc | 76,348 / 75,120 | 0,30 / 0,26 | 2,74 / 3,44 |
| Chính sketch | 76,140 / 75,090 | 1,35 / 1,16 | 7,52 / 7,81 |
| Bản vẽ khác của cùng photo | 76,160 / 75,126 | 1,24 / 1,17 | 7,57 / 7,41 |
| Bản vẽ khác nguồn nhưng cùng lớp | 76,193 / 75,154 | 0,23 / 0,24 | 2,62 / 3,03 |
| Bản vẽ khác lớp | 76,095 / 74,989 | 0,26 / 0,28 | 2,63 / 3,07 |

So với điểm cục bộ, cấu trúc của chính sketch tăng tỷ lệ tìm đúng ảnh mẫu trong top 10 toàn gallery **4,77 [3,44, 6,26] / 4,36 [2,97, 5,91]** điểm phần trăm. Thay bản vẽ nhưng giữ cùng nguồn ảnh vẫn hơn đối chứng khác nguồn cùng lớp 4,96 [3,52, 6,54] / 4,38 [3,03, 5,79] điểm. Điều này ủng hộ giả thuyết r giữ một phần thông tin chung của vật thể qua nhiều bản vẽ. Phép đo không xác nhận phần đó là hình dạng thuần túy. Ví dụ, kích thước và tư thế vật thể cũng có thể trùng nhau. Một hoán vị duy nhất chưa đo biến thiên khi đổi ghép cặp.

[Đối chứng hoán vị](../../../experiments/patch_relation_geometry/margins.py) · [Ext-1](results/margins-sketchy_1.json) · [Ext-2](results/margins-sketchy_2.json)

## Vì sao mAP không tăng cùng thứ hạng ảnh mẫu?

Xét bốn danh sách. A là thứ tự gốc. D là thứ tự sau khi bổ sung cấu trúc. B di chuyển đúng photo mẫu trong A đến hạng của nó trong D, giữ nguyên thứ tự tương đối mọi ảnh khác. C di chuyển photo mẫu trong D về hạng trong A. Lấy trung bình hai hiệu AP, (B−A+D−C)/2 cho di chuyển ảnh mẫu và (C−A+D−B)/2 cho thay đổi thứ tự còn lại. Tổng hai hạng bằng D−A đúng từng truy vấn. Đối với AP@200, khi ảnh mẫu nằm ngoài top 200 chỉ cần ghi nó ở hạng 201. Nếu cần điền vị trí trống, lấy ứng viên có điểm cao nhất chưa được chọn, ưu tiên dòng đầu khi hòa. Các thứ tự đầu cuối được kiểm tra theo hàm chấm KD-SBIR.

| Thay đổi mAP tính theo điểm | Ext-1 | Ext-2 |
|---|---:|---:|
| Chỉ do di chuyển ảnh mẫu, trung bình hai thứ tự can thiệp | +0,0012 [0,0009, 0,0017] | +0,0096 [0,0059, 0,0140] |
| Do thứ tự của các ảnh khác | −0,2095 [−0,3039, −0,1166] | −0,0401 [−0,3679, 0,2618] |
| Tổng | −0,2082 | −0,0305 |

Việc tăng hạng của photo mẫu gần như không thay đổi AP nếu các ảnh nó vượt qua cũng là ảnh đúng lớp. Giá trị của việc tách hai hiệu ứng là chỉ ra phần nào cần thay đổi nếu muốn vừa tìm đúng vật thể vừa nâng mAP. Kết quả cho thấy dùng hệ số bố cục cho mọi ứng viên gây thiệt hại ở thứ tự các photo khác trên Ext-1. Trên Ext-2, khoảng cho phần còn lại chứa 0. Các khoảng lấy bootstrap ghép cặp theo lớp 5.000 lần, seed 42, không hiệu chỉnh cho lựa chọn sau thăm dò.

[Mã thay hạng](../../../tf_sbir/source_rank_intervention.py) · [Kiểm thử mọi hoán vị 5 dòng và mọi ngưỡng](../../../tests/test_source_rank_intervention.py) · [Ext-1](results/attribution-sketchy_1.json) · [Ext-2](results/attribution-sketchy_2.json)

## Mã suy luận và tái lập

[PatchRelationRetrieval](../../../tf_sbir/patch_relation_retrieval.py) cho kết quả của nhánh cục bộ và r. API dùng đúng một lượt encoder cho mỗi ảnh. Tại block 8, thu 49 patch từ cùng luồng tính đang chạy đến block 12. Có thể bỏ hai bình phương chuẩn của đầu mút trong d vì P triệt chúng chính xác. Hai T4 trên Kaggle, CLIP ViT-B/32 đóng băng, 601 từ công khai và [4.096 mốc photo seen cố định](../layernorm-fiber/README.md). Giữ nguyên mọi ảnh trùng. Một mốc có cùng byte với một ảnh đánh giá. Không dò tham số hay dùng TU để chọn phương pháp.

~~~python
from PIL import Image
from tf_sbir.patch_relation_retrieval import PatchRelationRetrieval

model = PatchRelationRetrieval("ViT-B-32.pt", "anchors.pt")
with Image.open("sketch.png") as drawing, Image.open("photo.jpg") as photo:
    q = model.encode([drawing], "sketch")
    g = model.encode([photo], "photo")
score = model.scores(q, g)
~~~

[Chạy lại từ pixel](../../../experiments/patch_relation_geometry/pixels.py) chấm từng truy vấn với evaluator KD-SBIR. Kết quả [Ext-1](results/pixels-sketchy_1.json) đạt 76,139992 / 80,108329 và [Ext-2](results/pixels-sketchy_2.json) đạt 75,089954 / 73,242359. Chênh lệch mAP so với lượt dùng bộ nhớ đệm lần lượt là +0,000002 và −0,000079 điểm. Không truy vấn nào đổi trạng thái trúng top 10 nội lớp. Bốn phép thử một ảnh so với lô chứa cả bản sao cho sai số tọa độ cực đại 0,000031. Các biến thể đối chứng dùng hàm chấm theo lô, có đối chiếu theo từng truy vấn trên lô đầu mỗi 4.096 hàng.

Sau khi dựng dữ liệu của [phép đo 12 block](../paired-domain-geometry/README.md), dùng thư mục readouts từ phép đo đó. Chạy các module trong [thư mục thực nghiệm](../../../experiments/patch_relation_geometry) theo thứ tự capture, study, cross, quotient, margins, pixels và attribute. Tệp JSON từng lượt ghi commit và mã băm. Có thể kiểm tra các tệp lưu và công thức trên CPU.

~~~powershell
python -m experiments.patch_relation_geometry.verify
python -m pytest tests/test_patch_relation_geometry.py tests/test_displacement_quotient.py tests/test_source_rank_intervention.py -q
~~~
