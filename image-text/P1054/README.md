# P1054 · Z còn có thể tiến xa đến đâu?

**Giữ Z làm mốc. Dừng tối ưu các cách đọc đã có.** Ở hai tập phát triển, chưa có bằng chứng một cấu hình cố định trong 25 cách đọc tăng 4 điểm trên cả hai. Đáng kiểm tra thêm liệu có thể nhận ra lớp cạnh tranh khi không biết đáp án. Đây là tổng hợp và hậu kiểm từ AP đã lưu. Không có phương pháp mới được chấm trong lượt này.

## 1. So sánh cùng điều kiện

Z gốc dùng CLS gốc ở cả hai phía, một bộ 32.875 token CLIP, `a drawing of a {t}.` ở sketch, `a photo of the {t}.` ở photo, softmax β=100 rồi dot. Mỗi sketch độc lập. Giữ nguyên ảnh trùng. Sketchy Ext‑1 gồm 14.179 sketch, 17.100 photo, 25 lớp, mAP@all. Ext‑2 gồm 12.694 sketch, 12.552 photo, 21 lớp, mAP@200. Không dùng TU.

| Cấu hình cố định | Ext‑1 | Ext‑2 | Δ so với Z |
|---|---:|---:|---:|
| Z gốc | 75,10 | 73,29 | 0 / 0 |
| Z thay query photo bằng fixed-prefix, 49 patch | 75,94 | 74,47 | +0,84 / +1,18 |
| Z thay cả hai phía bằng fixed-prefix, 49 patch | 76,72 | 73,10 | +1,62 / −0,18 |
| Z sketch N49, photo F49 | 77,17 | 74,15 | +2,07 / +0,86 |
| DD, hai F49, hai prompt drawing, β=90 | 76,25 | 74,53 | +1,15 / +1,24 |
| P376, sketch N49, photo F49, hai prompt drawing, β=90 | 76,44 | 75,32 | +1,34 / +2,04 |

Trong [25 hàng](fixed25.csv), P376 có mức tăng thấp hơn giữa hai tập cao nhất. CI 95% ghép lớp cho Δ là [−0,34, 3,01] / [−0,37, 4,59]. Đây là so sánh hậu nghiệm. [P865](../P865/README.md) có 12 hàng. [P1052](../P1052/README.md) có 16 hàng cùng thước đo dot. Ba hàng trùng dùng bản P1052. Thay bằng bản P865 làm mốc tối đa từng sketch đổi dưới 0,00002 mAP. N là query tự nhiên, F là query từ CLS ban đầu. 49 chỉ đọc patch, 50 gồm CLS. [Hiệu ứng](effects.csv) · [Theo lớp](class.csv).
## 2. Ngay cả khi được chọn bằng nhãn

Chọn cột AP cao nhất theo nhóm đã chỉ định, giữ nguyên mọi thứ hạng bên trong từng cột. Chỉ các số cố định mới dùng để so phương pháp. Các cột còn lại dùng nhãn. Cả bảng chỉ xét những lựa chọn liệt kê trong [choices.csv](choices.csv).

| Lựa chọn | Tốt nhất riêng mỗi tập | Biết lớp | Biết ảnh nguồn | Biết đáp án từng sketch |
|---|---:|---:|---:|---:|
| 3 cách đọc sketch, photo gốc | 76,35 / 73,29 | 77,66 / 74,45 | 78,23 / 75,83 | 78,88 / 77,11 |
| 2 cách đọc photo, sketch gốc | 75,94 / 74,47 | 76,99 / 75,53 | 77,15 / 75,80 | 77,40 / 76,25 |
| 6 kết hợp, β và prompt gốc | 77,17 / 74,47 | 79,38 / 76,75 | 80,03 / 78,28 | 80,88 / 79,93 |
| 25 kết hợp, gồm cả đổi prompt và β | 77,17 / 75,32 | 79,79 / 79,67 | 80,85 / 81,74 | 82,05 / 83,92 |

Cột biết ảnh nguồn buộc mọi bản vẽ cùng ảnh dùng chung một cột được chọn theo AP trung bình có nhãn. Không dùng quan hệ này lúc suy luận. Muốn chạm 80 chỉ bằng chọn trong 25 cột theo từng sketch, phải thu được 70,5% / 63,1% mức tăng lý tưởng. Không có bộ chọn hợp lệ đạt mức này. Đây không phải cận của CLIP nói chung.

## 3. Phần mất mà cả 25 cấu hình đều gặp

Có 2.151 / 1.889 sketch đạt dưới 50 AP ở mọi cấu hình. Tỷ lệ 15,17% / 14,88% nhưng chiếm 52,12% / 51,93% tổng phần mất của Z so với 100. Z đạt 14,46 / 6,78 trong nhóm. Tốt nhất theo từng sketch chỉ đạt 22,39 / 17,83. Nếu giữ Z ở ngoài nhóm, mức tăng tối đa do chọn trong 25 cấu hình là 1,20 / 1,65 mAP.

Cho phép dùng nhãn để giữ Z hoặc dùng **một** từ trong 32 từ DD của từng sketch, vẫn chỉ thay nhóm này, mAP toàn tập đạt 79,52 / 81,37. Do đó ngay cả phép lựa chọn lý tưởng này vẫn thiếu trên Ext‑1. Danh sách từ lấy từ [P301](../P301/README.md) trên DD. Không có phép đo tương đương cho danh sách Z gốc trong phân tích này. [Theo nhóm](groups.csv).
## 4. Trong danh sách có bằng chứng cho lớp đúng không?

Tái tính phép đo [P302](../P302/README.md) từ AP từng từ theo lớp và danh sách 32 từ đầu của DD. Với từng sketch và một lớp giả định, chọn từ có AP cao nhất trên nửa A của gallery, chấm từ đó trên nửa B và đổi vai. Giữ nguyên mọi bản sao. Xét riêng nhóm khó nêu trên.

| Chỉ số hậu kiểm dùng nhãn | Ext‑1 | Ext‑2 |
|---|---:|---:|
| AP trung bình trên nửa kiểm tra khi chọn từ cho lớp đúng | 43,16 | 55,63 |
| Đổi sang danh sách từ ngẫu nhiên của sketch khác theo P302 | 20,94 | 24,35 |
| Chênh với hoán vị, CI 95% theo lớp | +22,21 [18,09, 26,70] | +31,28 [23,87, 39,49] |
| Có ít nhất một từ cho lớp đúng đạt AP ≥50 ở cả hai nửa | 36,91% | 54,42% |
| Trong nhóm ngay trên, có từ cũng ủng hộ ít nhất một lớp khác | 98,49% | 99,90% |

Từ ủng hộ lớp khác có thể khác từ cho lớp đúng. Ngưỡng 50 chỉ là cách mô tả. Khi chỉ phân nhóm theo AP của Z dưới 50, chênh so với hoán vị còn +33,33 / +41,30 điểm AP trên nửa kiểm tra. Đây là bằng chứng danh sách từ chứa tín hiệu về lớp. Phép đo so với lớp sai mạnh nhất có thiên lệch cực đại vì có 24 / 20 lớp sai để chọn. Không suy ra CLIP đánh giá lớp sai cao hơn từ tỷ lệ này. Nhóm được chọn bằng AP toàn tập nên chia gallery không tạo kiểm định độc lập.

[Đối chứng và CI](transfer.csv) · [Sai số khi tái tạo AP](transfer_check.json). Đổi vai chọn và chấm làm thay đổi mật độ gallery, đặc biệt ở mAP@200. Không so trực tiếp AP nửa gallery với mAP toàn gallery. Bootstrap ghép theo lớp 10.000 lượt, seed 42, giữ các lựa chọn đã xác định. Không hiệu chỉnh hậu chọn.
## 5. Những hướng đã thử

| Họ thí nghiệm | Bằng chứng và quyết định |
|---|---|
| Prompt, mô tả | [P08](../P08/P08-Z-full-prompts.md) chấm 16 cặp câu trên Ext‑1. Đổi riêng photo từ short sang plain được +0,65, CI chứa 0. [P865](../P865/README.md) thay câu photo ở N49/F49, β=90, cho −0,30 / +1,00. Không chọn câu riêng từng lớp. |
| Xóa hoặc hạ từ | P13 và P20 trên 900 sketch Ext‑1. Bỏ từ đầu sketch làm 77,07 còn 73,45. Xóa từ đầu photo ngoài top 16 sketch sửa 416 cặp nhưng làm hỏng 1.454 cặp mỗi truy vấn. P97 tách lỗi chung theo lớp và ảnh. |
| Biến đổi ảnh và bố cục | P14–P106 chứa cả các kiểm tra tác động màu, nét, vị trí và ghép ảnh nguồn. Không dùng biến đổi đầu vào làm phương pháp. [P954](../P952/README.md) và [P996](../P996/README.md) cho thấy khớp vùng hoặc đồng vị trí từ trên P376 chưa phân biệt lớp ổn định. |
| LayerNorm, attention, MLP | [P205](../P205/README.md), [P219](../P219/README.md), [P236](../P236/scores.csv). ProfileP cao hơn Z 2,66 trên Ext‑1, CI [−0,57, 6,10]. Khác cách tính điểm và chưa chứng minh tăng cả hai tập. [P241](../P241/README.md) bỏ residual sketch làm giảm cả hai. [P972](../P972/README.md) cho thấy nhiều truy vấn còn sai sau cả 18 thay đổi trên mẫu. |
| K, β, lũy thừa hạng, cosine và dot | [P237](../P237/README.md) gồm 32 dòng K và 46 dòng nhiệt độ, trọng số. Nền là Route. Dot tốt nhất trung bình 74,96 ở β=90 so với 74,91 ở β=100. Cosine tốt nhất 71,94. [P1052](../P1052/README.md) giữ nguyên xác suất từ, dot hơn cosine 5,57 / 7,16 trên P376. Z đã dùng dot. |
| Chọn từ, chọn lớp | [P288](../P288/README.md) dùng đáp án ở sketch đưa DD lên 88,44 / 91,04. [P301](../P301/README.md) chọn một từ tốt nhất trong 32 từ DD đạt 86,28 / 90,37. Đây là hai cách dùng nhãn. [P976](../P976/README.md) và [P977](../P977/README.md) đã nghiên cứu lớp gây nhầm trên mẫu. |
| Sửa lớp gây nhầm | [P1049–1051](../P1032/README.md) dùng nhãn hạ cả lớp của ảnh sai đầu tiên đạt 80,73 / 84,20. Xóa mỗi từ mang tên lớp đó chỉ đạt 77,37 / 76,50. Cả hai đều là phép chẩn đoán trên P376. |

## 6. Quyết định nghiên cứu

Giữ Z làm đối chứng. Kiểm tra lại trên chính sketch và photo của Z gốc độ phân biệt của một nhóm từ cùng mô tả vật thể khi tên thật bị loại khỏi nhóm. Đối chứng phải giữ hạng, số từ và độ phổ biến, tráo quan hệ giữa từ. Nếu không có tín hiệu độc lập trên cả hai tập, dừng hướng này. Nếu có, cần một cơ chế không nhãn, chỉ dùng CLIP, giải thích được vì sao giữ bằng chứng của đối tượng và loại nhiễu. Chưa có kết quả mới về mAP không nhãn. Không dùng lớp, quan hệ cùng nguồn, chọn theo dữ liệu đánh giá hoặc trộn từ điển khi suy luận.

Chạy `python -B transfer.py` (gọi `audit.py`) rồi `python -B benchmark.py` tại thư mục này với NumPy. [Đối chiếu](checks.json) · [Chỉ mục lịch sử](reports.csv). Chỉ mục do `index_reports.py` tạo trước khi cập nhật nhật ký trong workspace gốc, gồm kế hoạch, báo cáo, phản biện và bản trùng. Cột mentions là từ khóa để tra cứu. Số tài liệu không phải số lần chạy. Không tái chấm GPU hay đọc dữ liệu TU trong lượt này.
