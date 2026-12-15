# Độ mới và mức tăng có thể quy cho từng phần

**Nhận định.** Hệ thống đủ mạnh để làm mốc nghiên cứu cho SBIR không huấn luyện. Bằng chứng cho một phương pháp mới đủ sức cạnh tranh ở hội nghị A* còn thiếu. Mức tăng của toàn hệ thống gộp nhiều phép đọc. Cần phân biệt phần đã có tiền lệ, phần có đóng góp định lượng riêng và phần chủ yếu giúp giải thích cơ chế.

## Mốc gần nhất về phương pháp

| Công trình hoặc đối chứng | Điểm chung và giới hạn khi tuyên bố độ mới |
|---|---|
| [CLIP for All Things Zero-Shot Sketch-Based Image Retrieval](https://openaccess.thecvf.com/content/CVPR2023/papers/Sain_CLIP_for_All_Things_Zero-Shot_Sketch-Based_Image_Retrieval_Fine-Grained_or_CVPR_2023_paper.pdf) và [SeCo-SBIR](https://arxiv.org/abs/2608.03120) | Thích nghi CLIP cho SBIR và dùng tín hiệu ngữ nghĩa đã có tiền lệ. Điều kiện không huấn luyện, không gradient và tính riêng từng ảnh cần được báo bên cạnh độ chính xác. Không dùng chênh lệch giao thức để tuyên bố SOTA. |
| [Is CLIP Cross-Eyed?](https://arxiv.org/html/2604.05971v1) mục 5.2 | Công trình này triệt cạnh tự chú ý cuối của CLS rồi chuẩn hóa trên patch. Phần cần cô lập ở đây là dùng CLS đầu vào làm query, chuyển thành 12 bộ lọc cố định và đo tác động sau khi đã cố định việc bỏ cạnh. |
| [TraceCLIP](https://arxiv.org/abs/2607.26107) | Dùng các phần đóng góp riêng của patch vào thông điệp CLS để định vị ngữ nghĩa. Không thể coi việc tách patch thành các số hạng đóng góp là phát minh riêng của hệ thống này. Ở đây câu hỏi là cách đọc đó hỗ trợ đối sánh hai miền và xếp hạng ra sao. |
| [Selective Match Kernels](https://avrithis.net/data/pub/pdf/journ/J25.ijcv15.asmk.pdf) và [Decoupled Knowledge Distillation](https://arxiv.org/abs/2203.08679) | Có tiền lệ cho việc so phần dư theo từ thị giác và tách xác suất ngoài nhãn đích. Phép chiếu phần dư sau trùng tên trong từ điển CLIP khác về công thức và cách dùng. Mức tăng phải được đo khi mọi bước khác giữ cố định. |

Đây là đối chiếu nghiên cứu liên quan. Không đưa mô hình, dữ liệu, nhãn hay huấn luyện từ các bài này vào thí nghiệm. Chưa xác nhận được tính ưu tiên của công thức hoặc toàn bộ quy trình.

## Năm phép so sánh chính

Đã biết kết quả của hệ đầy đủ trước khi thiết kế đợt kiểm tra này. Ghi trước [năm cặp so sánh](../../../experiments/fixed_prefix_routing/compare.py) rồi mới tính lại các đối chứng còn thiếu với [cặp prompt quy định](README.md). B1 giữ k=601, β=30. Các ký hiệu dưới đây dùng cùng nghĩa ở cả ba bộ.

- B1 là cosine của truy vấn qua văn bản và photo gốc. Dùng chính xác vòng lặp từng truy vấn cho mức chuẩn. Trong phép nhân, dùng tích của các vector đơn vị và kiểm tra sai khác với vòng lặp.
- W₀ là tích vô hướng giữa hai phân bố tên của CLIP gốc. W thay bằng hai phân bố đã xử lý, gồm xác suất theo patch và prior của sketch cùng nhánh phản chiếu. Các phép đo W₀ và B1 × W₀ không cần ảnh seen.
- G gồm cosine text sau biến đổi đối ngẫu, cosine ảnh và hệ số hiệp phương sai. G cũ thay riêng cosine ảnh bằng đầu đọc trước khi cố định query. Các phiên bản G dùng cùng ngân hàng 4.096 ảnh seen. Vì vậy chênh lệch với B1 × W₀ bao gồm tác động của tài nguyên bổ sung.
- WG là hệ có bộ lọc cố định. Phương pháp đầy đủ nhân tiếp với một cộng mức xác nhận từ phần còn lại của phân bố tên.

Lấy mẫu lại 5.000 lần, seed 42. Mỗi lần gán trọng số cho 72 cụm lớp, dùng chung trọng số giữa các lớp trùng tên ở hai split Sketchy, giữ TU riêng. Tính trung bình theo truy vấn trong mỗi bộ rồi trung bình đều các bộ. Khoảng danh nghĩa là hai phân vị 2,5% và 97,5%. Để xét đồng thời năm so sánh, chia độ lệch khỏi ước lượng gốc cho độ lệch chuẩn bootstrap của từng cặp và lấy phân vị 95% của giá trị tuyệt đối lớn nhất trong mỗi lần rút. Dùng cùng hệ số đó lập năm khoảng đối xứng. Đây là kiểm tra độ nhạy có điều kiện trên gallery. Hiệu chỉnh chỉ áp dụng cho năm so sánh đã ghi, không bao gồm hàng loạt lựa chọn phương pháp trước đó.

## Kết quả theo lớp ở ba giao thức

| Điểm | Ext-1 | Ext-2 | TU | Trung bình mAP |
|---|---:|---:|---:|---:|
| B1 | 68,803 | 69,727 | 69,996 | 69,509 |
| W₀ | 74,587 | 71,589 | 72,743 | 72,973 |
| B1 × W₀ | 74,668 | 72,256 | 73,582 | 73,502 |
| B1 × W | 74,886 | 74,191 | 74,599 | 74,558 |
| G × W₀ | 76,945 | 74,009 | 74,399 | 75,118 |
| G cũ × W | 76,364 | 75,251 | 74,311 | 75,309 |
| G × W | 77,006 | 75,660 | 74,800 | 75,822 |
| Hệ đầy đủ | 77,040 | 75,735 | 74,836 | 75,870 |

![Năm chênh lệch mAP theo lớp với hai cách lập khoảng](contrasts.png)

[Mức tăng và khoảng 95%](contrasts.csv) · [Mã phân tích](../../../experiments/fixed_prefix_routing/verify_compare.py) · [Ext-1](results/compare-sketchy_1.json) · [Ext-2](results/compare-sketchy_2.json) · [Khóa so sánh](results/comparison-lock.json) · [TU](results/compare-tuberlin.json)

- **Toàn hệ thống.** Mức tăng 6,362 điểm so với B1 và 2,368 so với B1 × W₀ đều có khoảng đồng thời nằm trên 0. So với B1 × W₀, bỏ lần lượt từng cụm lớp và tính lại trung bình cho khoảng biến thiên từ 1,687 đến 2,542 điểm. Riêng TU có mức tăng 1,254 [−0,706, 3,263] theo khoảng từng phép, chưa đủ chắc để khẳng định thắng đối chứng đó trên từng bộ.
- **Phép nhân đơn giản.** B1 × W₀ đã hơn B1 3,993 điểm, khoảng 62,8% mức tăng tổng. Đây là phân rã theo thứ tự đặt phép nhân trước. Không gán tỷ lệ nhân quả cố định cho nhánh từ. Khi xét bốn ô B1 × W₀, B1 × W, G × W₀ và G × W, lấy trung bình hai thứ tự thay, đường từ thêm 0,880 [0,194, 1,622] và đường hình học thêm 1,440 [0,350, 2,833] điểm. Tương tác giữa hai đường là −0,352 [−0,607, −0,115]. Đây là các đối chiếu phụ với khoảng danh nghĩa.
- **Bộ đọc thị giác.** Khi giữ W và các hệ số khác, chuyển từ đầu đọc trước sang đầu đọc cố định cải thiện 0,513 điểm [0,082, 0,945] theo khoảng đồng thời. Cần cô lập riêng ảnh hưởng của query và cạnh CLS vì cả hai thay đổi trong so sánh này.
- **Kiểm chứng các tên còn lại.** Phần dư theo tên chỉ thêm 0,048 điểm [−0,055, 0,152] theo khoảng đồng thời. Không đủ cơ sở quy mức tăng AP của cả hệ cho bước cuối. Mức tăng có dấu dương trên cả ba bộ cũng không loại trừ bất định theo lớp.

Ở TU, thay vòng lặp cosine B1 bằng phép nhân ma trận làm mAP thay đổi khoảng 0,000075 điểm, ΔP tuyệt đối tối đa của một truy vấn là 0,01 theo thang 0–1 do làm tròn. Dùng vòng lặp chuẩn làm mốc khi tính chênh lệch. Đối với hệ đầy đủ và WG, sai số điểm từng truy vấn khi kiểm tra lại nhỏ hơn 0,000001 theo cùng thang.

## Tín hiệu ở mức vật thể

Các thước đo này là phép phân tích phụ. Ảnh mẫu phải thắng ảnh khác **cùng lớp**, khác với AP của SBIR theo lớp. Có 100 ảnh mẫu khác ID trong một lớp, mỗi ảnh có một hoặc nhiều bản vẽ. Mỗi lần so với toàn bộ các ảnh còn lại trong lớp, gồm cả photo mở rộng. Hòa điểm được tính nửa lần thắng.

| Thêm phần dư theo tên vào WG | Ext-1 | Ext-2 |
|---|---:|---:|
| Thay đổi xác suất thắng trong lớp, điểm % | +0,330 [0,113, 0,560] | +0,283 [0,150, 0,428] |
| Mỗi ảnh mẫu có tổng trọng số bằng nhau, điểm % | +0,324 [0,098, 0,551] | +0,276 [0,152, 0,412] |
| Trúng nguồn top 10 trước → sau | 472 → 504 | 489 → 507 |
| Lượt mới trúng / mất lượt trúng | 63 / 31 | 55 / 37 |
| Thay đổi tỷ lệ trúng, điểm % | +0,226 [0,101, 0,350] | +0,142 [−0,024, 0,312] |
| ID nguồn trúng ít nhất một lần trước → sau | 241 → 270 | 221 → 239 |

[Kiểm tra theo ID nguồn](../../../experiments/fixed_prefix_routing/verify_sources.py) cho cùng chiều về tỷ lệ thắng, kể cả khi chia đều trọng số cho các bản vẽ của từng photo. Không xóa hay gộp hàng gallery. Không suy ra cải thiện lớn về instance retrieval từ hai con số nhỏ. Cần kiểm định trên nguồn độc lập nếu muốn nâng thành phát biểu chính.

## Thay riêng query và đối chiếu với tiền lệ trực tiếp

Bốn điều kiện dùng cùng 49 vector value từ patch và cùng đầu ra chiếu của CLIP. Trong cột có cạnh tự chú ý, key của CLS tham gia mẫu số nhưng value của CLS không được cộng. Khi bỏ cạnh, softmax chỉ dùng 49 patch. Hai hàng dùng lần lượt query của CLS trước block cuối hoặc query cố định từ CLS ban đầu sau khi cộng vị trí và chuẩn hóa. Mỗi đầu đọc tính lại phép chuẩn hóa theo cùng danh sách photo seen. Đây là so sánh trên cấu hình đã biết, thực hiện sau khi xem [lượt trước](../static-patch-read/README.md).

| Query | Mẫu số softmax | Ảnh–ảnh Ext-1 / Ext-2 / TU | Hệ đầy đủ Ext-1 / Ext-2 / TU |
|---|---|---:|---:|
| CLS cuối | 50 | 65,117 / 65,129 / 61,785 | 76,387 / 75,355 / 74,362 |
| CLS cuối | 49 | 66,332 / 65,542 / 62,060 | 76,558 / 75,459 / 74,435 |
| CLS đầu vào | 50 | 68,815 / 67,253 / 65,098 | 76,899 / 75,596 / 74,962 |
| CLS đầu vào | 49 | 69,389 / 68,045 / 64,354 | 77,040 / 75,735 / 74,836 |

Ở cùng mẫu số 49, thay query tăng trung bình **2,618 [1,467, 3,932]** điểm mAP khi dùng nhánh ảnh–ảnh và **0,387 [0,153, 0,649]** điểm khi dùng toàn hệ. Chênh giữa hai mức tăng 2,231 [1,252, 3,343] điểm. Đây là khoảng danh nghĩa bổ sung, tách khỏi năm cặp của biểu đồ. Từng split khi dùng toàn hệ là +0,482 [0,165, 0,830], +0,276 [−0,172, 0,817] và +0,402 [0,082, 0,751]. Nếu lấy trung bình hai thứ tự can thiệp, thay query đóng góp 0,419 [0,145, 0,725] còn bỏ cạnh đóng góp 0,084 [−0,007, 0,178]. Hiệu quả phụ thuộc đường chấm. Riêng TU, cấu hình có query đầu vào và mẫu số 50 đạt 74,962 so với 74,836 của cấu hình đã khóa. Không thay cấu hình sau khi xem TU.

[Thiết kế 2 × 2 và mã chạy](../../../experiments/fixed_prefix_routing/query.py) · [Kiểm chứng](../../../experiments/fixed_prefix_routing/verify_query.py) · [Ext-1](results/read-sketchy_1.json) · [Ext-2](results/read-sketchy_2.json) · [Khóa riêng](results/read-lock.json) · [TU](results/read-tuberlin.json)

## Giới hạn của AP giải thích được bao nhiêu?

Một kiểm tra phụ trên Sketchy giữ nguyên từng thay đổi AP tuyệt đối ở nhánh thị giác. Nếu áp nó lên AP của toàn hệ trước khi thay query, phần nào sẽ rơi ngoài đoạn [0,1]? Gọi ΔV là thay đổi ở ảnh–ảnh, F là AP trước thay query của toàn hệ. Giá trị giả định khả thi là clip(ΔV,−F,1−F). Đây chỉ là phép tính sau khi chấm. Không can thiệp vào điểm hoặc thứ tự.

| Đại lượng | Ext-1 | Ext-2 |
|---|---:|---:|
| ΔV quan sát | +3,057 | +2,503 |
| Phần tăng trừ phần giảm nằm ngoài đoạn | +1,726 | +1,989 |
| Thay đổi giả định sau giới hạn | +1,332 | +0,514 |
| Thay đổi toàn hệ thực tế | +0,482 | +0,276 |
| Phần còn lệch | +0,850 [0,164, 1,475] | +0,238 [−0,631, 1,133] |

Thay F bằng mọi truy vấn khác cùng lớp, lấy trung bình đều, cho phần nằm ngoài đoạn 1,832 / 2,187 điểm. Chênh lệch ghép đúng trừ ghép chéo là −0,107 [−0,303, 0,086] / −0,198 [−0,468, 0,097]. Có giới hạn cơ học đối với việc bê nguyên mức tăng từ nhánh yếu sang nhánh mạnh. Dữ liệu chưa cho thấy giới hạn đó gắn riêng với truy vấn hưởng lợi. Một phép đối chiếu trực tiếp giữa những cặp photo có thể đổi hạng còn cần thiết để tìm nguồn suy giảm. [Mã tính](../../../experiments/fixed_prefix_routing/range_check.py).

## Hàm ý cho nghiên cứu

Phần có cơ sở rõ nhất để nghiên cứu tiếp là vì sao cùng tập patch có thể phân biệt ảnh tốt hơn khi bỏ phụ thuộc vào CLS cuối trong query. Cần phân biệt hai cách giải thích. Query cuối có thể ưu tiên một phần nội dung chung giữa nhiều ảnh. Hoặc đầu đọc cố định chỉ cải thiện những đối thủ mà nhánh từ đã xử lý. Cần đối chiếu đối thủ sai lớp trên cùng ảnh, giữ cố định thông tin khác trong điểm và đo số lần thay query sửa được chính các cặp còn xếp sai. Giá trị khoa học sẽ cao hơn nếu dự đoán trước được khi nào một can thiệp giúp hoặc hại trên dữ liệu độc lập.

```text
python -m experiments.fixed_prefix_routing.verify_compare
python -m experiments.fixed_prefix_routing.verify_query
python -m experiments.fixed_prefix_routing.verify_sources
python -m experiments.fixed_prefix_routing.range_check
python -m experiments.fixed_prefix_routing.figure
```

Hai lần kiểm tra bổ sung dùng cùng cú pháp và thứ tự khóa của [chạy lại từ ảnh](README.md). Thay tên chương trình replay bằng compare và commit `c6972cfcdd621f4c8e62a9cd40c151fbcd154acd`, sau đó query và commit `a1c87806817cc4484a638f57771d49d3b9844a77`. Dùng mã băm khóa tạo riêng ở mỗi lần, lưu mọi báo cáo của lượt trước. Lần thực thi hiện tại giữ đúng khóa gốc, xem [khóa giao thức](results/prompt-lock.json).
