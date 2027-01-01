# Nhiều patch cùng chọn một ảnh có giúp tìm đúng đối tượng?

**Dừng thiết kế bỏ phiếu của cả 49 patch.** Trên nhóm khó, trong 200 đề xuất có trung bình 6,86 và 8,16 photo đúng. FP toàn ảnh tìm được 17,91 và 23,83 trong cùng điều kiện. Dù một số patch đúng lặp lại trên hai nửa gallery, các patch khác thường cùng ủng hộ một lớp sai mạnh hơn. Chưa có bộ chọn không nhãn từ phép đo này.

[Giao thức trước khi chấm](CORETRIEVAL_PROTOCOL.md) · [Cách kiểm chứng và tái lập](CORETRIEVAL_REPLAY.md) · [Kết quả nhánh trước](RIVAL_RESULTS.md)

## Thiết kế

Sử dụng cùng CLIP ViT-B/32 đóng băng, mỗi lượt một sketch. Sketchy Ext-1 có 14.179 sketch, 17.100 photo và 25 lớp. Ext-2 có 12.694 sketch, 12.552 photo và 21 lớp. Cả hai đều là tập phát triển đã xem nhiều lần và có bốn lớp chung. Mỗi patch đã đi qua 11 block, có thông tin ngữ cảnh của cả hình. Dùng riêng từng vector value đã chiếu ở lần đọc cuối để xếp hạng toàn bộ photo trong không gian FP. Mỗi patch gửi đúng K phiếu cho K ảnh gần nhất. Không dùng danh sách của QG hay FP toàn ảnh để giới hạn tìm kiếm. K bằng 200 trên toàn bộ và 100 trên nửa gallery.

Đặt v là số patch bỏ phiếu cho một photo. Điểm thô là v. Số cặp cùng chọn ảnh này là v(v−1)/2. Điểm chính trừ khỏi số cặp quan sát được trung bình số cặp ở ba lần trộn vector của chính sketch. [Phép trộn](PATCH_IDENTITY.md) giữ chuẩn, góc với FP, trung bình và moment bậc hai. Với bốn bộ vector, lần lượt dùng từng bộ làm quan sát và ba bộ còn lại làm tham chiếu. Quy tắc đối xứng về cách chấm. Các bộ có cấu trúc phụ thuộc, không suy diễn phép trộn là kiểm định hoán vị chính xác.

Lợi ích riêng của phép trừ được kiểm tra bằng phiếu thô. Thứ tự phá hòa là số phiếu, tổng K+1 trừ hạng trên các danh sách có ảnh, rồi thứ tự photo ngẫu nhiên cố định. Việc ghi điểm dưới dạng số nguyên trong [mã chấm](patchstudy/cr_ballot.py) nhân hiệu số cặp với 3 trước khi dùng các tiêu chí phá hòa. Trên cả sáu gallery, toàn bộ K ảnh được lấy bởi điểm chính và các đối chứng trộn đều có ít nhất hai phiếu. Hai phiếu chưa đủ để phân biệt cách đọc thật với đối chứng.

## Phép đo chính

Mốc QG dùng cùng checkpoint, thêm từ điển CLIP và thống kê lân cận của photo. Nhóm chính là các sketch có 0 ảnh đúng trong cả hai top K của QG và QG bỏ từ chi phối, xác định sau khi ghi thứ tự. Nhóm này khó đối với hai truy vấn ngữ nghĩa, FP vẫn có thể tìm đúng. D là 100 lần số ảnh đúng mới nằm ngoài top K của QG chia K. Khi QG không có hit, D chính là P@K. Tất cả kết quả theo điểm phần trăm, các khoảng 95% dùng 10.000 bootstrap ghép cặp theo lớp trong nhóm, seed 42.

| Split | Sketch | Điểm chính | Trộn | Phiếu thô | Trộn thô | FP | Chính trừ trộn [95%] | Chính trừ FP [95%] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ext-1 | 1.228 | 3,43 | 5,46 | 3,43 | 3,97 | 8,95 | −2,03 [−3,24, −1,00] | −5,52 [−10,65, −1,36] |
| Ext-2 | 1.437 | 4,08 | 4,51 | 2,39 | 2,75 | 11,91 | −0,43 [−1,22, +0,08] | −7,83 [−9,96, −4,61] |

Ở Ext-2, khoảng so với trộn của điểm chính chứa 0. Phiếu thô thật cũng kém trộn thô −0,54 [−0,92, −0,20] và −0,36 [−0,59, −0,18]. Điểm chính tìm được ít nhất một ảnh đúng ở 56,76% và 76,97% sketch khó. Tuy nhiên lớp đúng đứng đầu theo số ảnh trong K đề xuất chỉ ở 2,69% và 1,39%. Nhiều lượt tìm thấy một vài ảnh đúng vẫn trả về chủ yếu là ảnh sai.

Khi tách gallery theo seed 42, chỉ dùng nửa nguồn để xác định nhóm. Cột trực tiếp tính D từ các danh sách sinh lại độc lập trên nửa đích. Cột chuyển tâm lấy trung bình vector của K photo có điểm cao nhất theo từng cách trên nguồn, sau khi trừ trung bình nguồn và chuẩn hóa từng hàng, rồi xếp hạng đích trong cùng hệ tọa độ. Các bộ trong một ô lần lượt là **thật / trộn / FP**. Cả hai cách đều so với top 100 QG trên đích.

| Nguồn → đích | Số sketch | D trực tiếp | D chuyển tâm | D trực tiếp khi loại bản sao |
|---|---:|---:|---:|---:|
| Ext-1 A → B | 1.292 | 3,61 / 5,67 / 9,00 | 2,32 / 6,26 / 9,08 | 3,61 / 5,67 / 9,00 |
| Ext-1 B → A | 1.332 | 3,40 / 5,49 / 9,29 | 2,33 / 6,02 / 9,05 | 3,40 / 5,51 / 9,30 |
| Ext-2 A → B | 1.524 | 4,39 / 4,84 / 12,71 | 1,22 / 2,22 / 10,65 | 4,43 / 4,86 / 12,69 |
| Ext-2 B → A | 1.496 | 4,10 / 4,45 / 11,29 | 1,47 / 1,96 / 10,00 | 4,14 / 4,48 / 11,27 |

Mỗi nửa đích có 5 và 25 photo có vector FP trùng từng byte với bên nguồn. Bỏ các ảnh này khỏi kết quả đích rồi lấy bù theo thứ tự đã lưu cho cùng kết luận, kể cả chuyển tâm. Kiểm tra không xử lý gần trùng hoặc ảnh hưởng gián tiếp trong chỉ mục. [Độ nhạy Ext-1](patchstudy/cr_copies_1.json) · [Ext-2](patchstudy/cr_copies_2.json)

**Nhóm phụ cùng trượt QG và FP.** Có 459 và 251 sketch, khác nhóm chính. D của điểm chính hơn trộn +0,64 [0,05, 1,04] ở Ext-2, giảm −0,29 [−0,59, +0,08] ở Ext-1. D tuyệt đối chỉ 0,86 và 1,51. Bỏ từ chi phối trong QG đạt 3,04 và 6,85 trên cùng nhóm. Nhóm này được chọn theo kết quả thất bại của FP nên không dùng để khẳng định vượt FP.

## Nếu dùng trực tiếp làm thứ hạng cuối

| Cách xếp hạng | Ext-1 mAP@all | P@100 | Ext-2 mAP@200 | P@200 |
|---|---:|---:|---:|---:|
| QG | 84,05 | 83,58 | 77,65 | 76,90 |
| FP | 69,16 | 76,85 | 64,69 | 61,53 |
| Đếm phiếu | 18,12 | 12,68 | 13,78 | 14,18 |
| Đếm phiếu trên trộn | 20,55 | 19,58 | 16,34 | 17,51 |
| Điểm chính | 5,96 | 6,02 | 11,65 | 12,41 |
| Điểm chính trên trộn | 15,35 | 32,75 | 22,64 | 23,97 |

Đây là kiểm tra trực tiếp tín hiệu đề xuất. Điểm chính là chênh lệch so với trộn. Nhiều ảnh có điểm bằng 0 và một ảnh được cả hai phía ủng hộ mạnh có thể nhận điểm âm. Vì vậy mAP toàn bộ đặc biệt nhạy với phần đuôi. Kết luận dừng dựa vào D ở K, kiểm tra tách gallery và đối chứng phiếu thô. Nếu thay toàn bộ top 200 của QG, phương pháp thêm 166.324 / 212.000 hit và mất 2.303.771 / 1.849.218 hit trên toàn bộ truy vấn. [Kết quả Ext-1](patchstudy/cr_grade_1.json) · [Ext-2](patchstudy/cr_grade_2.json)

## Vì sao nhiều patch đúng vẫn bị lấn át?

Dùng nhãn sau khi chấm để đo hai mức khác nhau. Với từng patch, lớp dẫn đầu là lớp có nhiều photo nhất trong K, hòa không tính. Với từng cặp patch, đếm cặp photo khác nhau mà cả hai cùng thuộc một lớp. Cộng theo lớp rồi tìm lớp dẫn đầu duy nhất. Không dùng số đếm có nhãn để tạo thứ hạng.

| Phép đo trên nhóm chính | Ext-1 thật | Ext-1 trộn | Ext-2 thật | Ext-2 trộn |
|---|---:|---:|---:|---:|
| Ít nhất một patch dẫn đầu đúng lớp, % sketch | 63,44 | 53,77 | 71,54 | 57,74 |
| Ít nhất hai patch dẫn đầu đúng lớp, % sketch | 44,46 | 40,64 | 51,01 | 40,39 |
| Số patch có lớp đúng dẫn đầu trung bình | 2,79 | 2,79 | 2,58 | 2,30 |
| Số patch ủng hộ lớp sai mạnh nhất trung bình | 14,95 | 16,00 | 29,17 | 30,35 |
| Tỷ lệ cặp phiếu cùng một ảnh đúng, % | 0,00398 | 0,00438 | 0,00324 | 0,00368 |
| Tỷ lệ cặp khác ảnh cùng lớp đúng, % | 0,614 | 0,683 | 0,543 | 0,554 |
| Lớp đúng thắng theo cặp khác ảnh, % sketch | 3,66 | 4,67 | 1,46 | 1,44 |

Mẫu số ở hai hàng tỷ lệ cặp là 1.176 K². Về sự hiện diện của ít nhất hai patch đúng, mức tăng so với trộn là +3,83 [2,39, 5,79] và +10,62 [4,44, 14,88] điểm. Lợi thế về sự hiện diện không chuyển thành lợi thế về tổng số cặp đúng. Khi tính trên hai nửa độc lập trong cùng nhóm trên toàn gallery, lớp dẫn đầu theo cặp trùng **cùng một lớp sai** ở 48,29% và 97,22% sketch. [Phân rã Ext-1](patchstudy/cr_classes_1.json) · [Ext-2](patchstudy/cr_classes_2.json)

## Cùng vị trí có còn đúng khi đổi photo?

Hậu kiểm được ghi tại `84eafe44` sau khi có kết quả Ext-1. Đếm vị trí mà cùng patch có lớp đúng dẫn đầu ở cả hai nửa. Nếu hai nửa có a và b vị trí đúng, tráo ngẫu nhiên vị trí giữ nguyên a và b cho phân phối siêu bội của số vị trí trùng nhau. Đối chứng này đo tác dụng lặp cùng vị trí, không giả định độc lập giữa ảnh.

| Nhóm chính | ≥ 2 vị trí đúng lặp | Kỳ vọng khi tráo | Trộn khớp | Thật trừ trộn [95%] | Có lớp sai lặp mạnh ít nhất bằng lớp đúng |
|---|---:|---:|---:|---:|---:|
| Ext-1 | 509/1.228 (41,45%) | 9,90% | 37,81% | +3,64 [2,09, 5,68] | 454/509 (89,19%) |
| Ext-2 | 681/1.437 (47,39%) | 5,71% | 36,30% | +11,09 [4,34, 15,90] | 665/681 (97,65%) |

Khi chỉ dùng nửa nguồn để xác định nhóm, tỷ lệ có ít nhất hai vị trí lặp đúng là 42,18% / 41,97% và 48,10% / 47,33% theo hai chiều. Ngay cả khi yêu cầu lặp ở đúng vị trí, có trung bình 5,91 / 3,77 lớp sai được ít nhất hai vị trí cùng ủng hộ trong nhóm chính. Lớp đúng được nhiều vị trí lặp hơn mọi lớp sai ở 4,48% / 1,11% sketch. Tính ổn định qua hai tập photo chưa đủ để chọn đúng đối tượng. [Kiểm tra Ext-1](patchstudy/cr_minority_1.json) · [Ext-2](patchstudy/cr_minority_2.json)

## Vì sao lớp sai có thể lặp lại?

Trong nhóm chính, khi lớp dẫn đầu theo **cặp photo khác nhau cùng lớp** bị sai, các lỗi tập trung vào một vài lớp. Thử ba ảnh hằng sau khi quan sát hiện tượng này. Đầu vào RGB 224×224 được đặt tất cả kênh lần lượt bằng 255, 127 và 0 rồi qua đúng chuẩn hóa CLIP và bộ đọc patch. Đo nhãn sau khi đã ghi danh sách. Đây là phép chẩn đoán với các gallery cụ thể. Không diễn giải thành dự đoán nhãn của CLIP gốc trên ảnh trắng.

| Split | Lớp sai phổ biến nhất | Số lần / tổng lỗi | Tỷ lệ photo lớp đó | Dẫn đầu với trắng, xám, đen | Số patch ảnh trắng cùng dẫn đầu lớp này |
|---|---|---:|---:|---|---:|
| Ext-1 | bell | 607 / 1.183 (51,31%) | 4,09% | bell cả ba | 20 / 49 |
| Ext-2 | door | 1.333 / 1.416 (94,14%) | 5,58% | door cả ba | 46 / 49 |

Hai nửa đều cho cùng lớp dẫn đầu trên mỗi ảnh hằng. Trên sketch thật, door vẫn chiếm 94,73% và 94,23% số lỗi theo hai nửa Ext-2. Ở Ext-1, bell chiếm 72,02% trên A và 24,53% trên B, nơi umbrella phổ biến hơn. Mức tập trung có thể nhạy với thành phần gallery.

Phân loại mỗi vị trí 32×32 sau khi đổi kích thước. “Trắng” nghĩa là mọi kênh của mọi pixel đều bằng 255. Các vị trí còn lại gọi tắt là “có nét”, có thể gồm nhiễu và nội suy. So sánh lớp đứng đầu của từng vị trí trên sketch thật với **cùng vị trí** trên ảnh trắng. Tỷ lệ tính theo số vị trí trong từng nhóm.

| Split | Vị trí | Số lượng | Lặp cùng lớp sai như ảnh trắng | Lớp đúng dẫn đầu |
|---|---|---:|---:|---:|
| Ext-1 | Trắng | 40.073 | 37,48% | 3,08% |
| Ext-1 | Có nét | 20.099 | 4,75% | 10,92% |
| Ext-2 | Trắng | 48.286 | 77,93% | 1,82% |
| Ext-2 | Có nét | 22.127 | 5,17% | 12,81% |

[Chẩn đoán ảnh hằng Ext-1](patchstudy/cr_blank_1.json) · [Ext-2](patchstudy/cr_blank_2.json)

### Kiểm tra vai trò của số lượng khoảng trắng

Có nhiều vị trí trắng nên phần lớn cặp sẽ chứa ít nhất một vị trí trắng ngay cả khi nhãn vị trí không liên quan. Với W vị trí trắng, tỷ lệ này dưới hoán vị đều là 1−(49−W)(48−W)/(49×48). Tách số cặp phiếu khác ảnh cùng lớp thành trắng–trắng, trắng–nét và nét–nét rồi đối chiếu tổng với phép đếm trước. Dùng những sketch trong nhóm chính có lớp sai dẫn đầu. Tính tỷ lệ theo từng sketch rồi trung bình, loại khỏi từng hàng các sketch có mẫu số bằng 0.

| Split | Lớp đang xét | Sketch | Phần cặp có trắng | Nền theo W | Hiệu [95%] |
|---|---|---:|---:|---:|---:|
| Ext-1 | Sai dẫn đầu | 1.183 | 85,24% | 87,20% | −1,96 [−5,46, +0,70] |
| Ext-1 | Đúng | 1.151 | 49,37% | 87,00% | −37,62 [−43,89, −29,30] |
| Ext-2 | Sai dẫn đầu | 1.416 | 94,69% | 88,38% | +6,32 [4,53, 7,69] |
| Ext-2 | Đúng | 1.415 | 37,01% | 88,37% | −51,36 [−61,48, −38,13] |

Ext-2 cho thấy cặp có trắng ủng hộ lớp sai dẫn đầu nhiều hơn mức dự kiến theo số vị trí. Ext-1 chưa cho thấy hiệu ứng đó. Cả hai split đều cho thấy cặp đúng tập trung vào hai vị trí có nét nhiều hơn kỳ vọng theo số lượng. Với cùng mặt nạ và cùng lớp đúng trên các sketch có mẫu số dương cả bốn lần, phần cặp có trắng ở token thật thấp hơn bản trộn 13,50 [8,75, 17,88] và 3,81 [−0,40, 7,38] điểm. Khoảng thứ hai chứa 0.

Tách riêng biên giữa lớp sai dẫn đầu và lớp thật, cộng số cặp phiếu trên toàn bộ các trường hợp sai rồi mới chia cho tổng biên. Trắng–trắng, trắng–nét, nét–nét lần lượt chiếm 61,17%, 22,56%, 16,28% ở Ext-1 và 91,41%, 6,88%, 1,72% ở Ext-2. Trong phần nét–nét, lớp đúng vượt riêng đối thủ sai ban đầu ở 400/1.183 và 1.003/1.416 trường hợp. Còn các đối thủ khác, nên các con số này chưa cho biết có thể sửa được bao nhiêu lỗi. Nhãn được dùng để phân rã phiếu. Chưa thực hiện bỏ vùng trắng hoặc chấm một phương pháp mới.

[Phân rã Ext-1](patchstudy/cr_partition_1.json) · [Ext-2](patchstudy/cr_partition_2.json)

## Quyết định nghiên cứu

Cả ba điều kiện đều thất bại ở cả hai split. Dừng cơ chế đếm đồng thuận trên 49 patch, không chỉnh K hoặc trộn thêm điểm QG. Không mở TU-Berlin vì chưa có cấu hình đạt tiêu chí. Phần tăng riêng của đề xuất chưa đạt yêu cầu.

Phát hiện đáng giữ là một số vị trí thiểu số nhận ra lớp đúng ổn định trên photo khác. Khả năng lặp còn mạnh hơn ở đối tượng sai. Các vị trí trắng thường tái hiện đầu ra của ảnh hằng và các cặp đúng tập trung ở vị trí có nét. Chưa tách biệt vai trò của nội dung nét, vị trí trên lưới, ngữ cảnh từ 11 block trước và mật độ từng vùng gallery. [Darcet và cộng sự, ICLR 2024](https://openreview.net/pdf?id=2dnO3LLiJ1) đã nghiên cứu các token có chuẩn lớn trong vùng nền ở ViT. Phép đo này không đo chuẩn lớn hoặc xác định token làm nhiệm vụ lưu trữ. Không gán hai hiện tượng cho cùng cơ chế.

**Câu hỏi cho đợt tiếp theo** là liệu cách sắp xếp nét trong vùng có làm đổi thứ tự giữa lớp đúng và các lớp sai đã lặp hay không, sau khi giữ cố định vị trí, số patch có nét và lượng mực. Có thể đo trước bằng can thiệp có đối chứng trên cùng sketch, so cặp vị trí có lượng mực tương đương khi giữ hay thay đổi cấu trúc nét. Chỉ dùng nhãn để kiểm tra sau khi cố định cách so sánh. Nên đối chiếu với bộ lọc trắng đơn giản, cosine FP và trộn khớp hình học. Nếu không hơn các đối chứng trên cả hai split và qua tách gallery thì dừng. Phép kiểm tra này khác [theo dõi nét qua lưới](patchstudy/strokegrid_report.md), vốn đã thua cosine FP. Chưa có kết luận về tính mới hay khả năng triển khai.

## Kiểm chứng

[Chương trình kiểm tra độc lập](patchstudy/cr_verify.py) tái dựng 1.008 thứ tự mẫu bằng NumPy và kiểm tra 241.857 phép đếm ảnh đúng mới trên ba cách xếp hạng và ba gallery. Chấm lại toàn bộ 26.873 thứ tự chính bằng evaluator KD-SBIR với điểm đơn điệu bảo toàn hoán vị, sai khác AP lớn nhất dưới 0,000016 điểm. [Bài kiểm tra nhỏ](patchstudy/cr_toy.py) chạy 1.764 danh sách patch, 36 phân rã cặp, 198 kết quả xếp hạng và 199 trường hợp kỳ vọng dưới hoán vị. [Mã kiểm toán tổng hợp](patchstudy/cr_audit.py) kiểm tra các mốc và hàm băm từ [phiên T4](patchstudy/cr_manifest.json). Các khoảng bootstrap ở phần hậu kiểm dùng để mô tả, chưa hiệu chỉnh cho nhiều phép đo.
