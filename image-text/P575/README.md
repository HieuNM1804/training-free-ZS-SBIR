# P575–P590 · Khi nhận ra ảnh nguồn chưa đủ để tìm đúng lớp

So khớp bố cục làm tăng khả năng phân biệt hai ảnh cùng lớp nhưng phụ thuộc mạnh vào việc người vẽ có nhìn chính bức ảnh đó hay không. Đây là phát hiện trên 83 lớp tham chiếu của Sketchy. Cần kiểm chứng tiếp trên gallery đầy đủ và tách nội dung khỏi vị trí trước khi quy nguyên nhân cho CLIP.

## Điều kiện

- A và B chấm riêng từng sketch với từng photo, không dùng thống kê tham chiếu. D dùng 1.328 cặp sketch cùng nguồn, 16 nguồn mỗi lớp. Loại khỏi danh sách lớp tham chiếu hợp của hai split phát triển, đối chiếu hash tệp sketch. Các ảnh nguồn, ảnh trùng trong gallery đánh giá vẫn giữ đủ. Cùng nguồn không đảm bảo khác người vẽ.
- Hai mẫu khóa mỗi lớp 40 sketch. Ext‑1 có 1.000 truy vấn và 17.100 photo, Ext‑2 có 840 và 12.552. Điểm lần lượt là mAP@all và mAP@200 theo KD-SBIR. Bootstrap ghép cụm lớp 10.000 lần, seed 42. Đây là mẫu phát triển. Các CI là theo từng so sánh, chưa hiệu chỉnh nhiều phép thử.
- CLIP ViT-B/32 đóng băng, RGB gốc, một lần truyền, một query mỗi lượt. Xem [kế hoạch](plan.md), [mã worker](experiments/one_sketch/abd.py) và [nhật ký](evidence.json). Các điểm DD chỉ dùng từ điển đơn 32.875 token. Không dùng TU.

## Phép thử và quyết định

| Cấu hình | Ext‑1 | Ext‑2 | Quyết định |
|---|---:|---:|---|
| DD | 76,42 | 74,51 | Đối chứng D |
| D P575 lọc trục biến thiên | 26,86 | 27,87 | Loại |
| D P578 độ lặp lại từng trục | 60,79 | 60,48 | Loại |
| FP thuần ảnh | 70,15 | 64,68 | Đối chứng A và B |
| A P576 tương quan độ dời | 6,34 | 11,23 | Loại |
| B P576 giải thích bằng vùng ảnh | 60,70 | 56,46 | Loại |
| B P582 lược bỏ độc lập | 67,36 | 65,81 | Loại |
| B P583 lược bỏ theo mảng | 69,66 | 62,91 | Loại |

Dữ liệu ghép cặp ở [P575](d575.csv), [P578](d578.csv), [P579](d579v.csv), [P576](ab576.csv), [P580](ab580.csv) và [P581–P583](../P581/README.md). Không có ứng viên đủ điều kiện chấm toàn tập.

## Chẩn đoán bằng ảnh nguồn trên 83 lớp tách biệt

[P585](d585.csv) so với 15 ảnh sai cùng lớp. Trừ trung bình bản đồ patch và đối sánh theo tọa độ đạt 72,58% thắng cặp, FP đạt 61,79%. [P586](d586.csv) cố định 15 ảnh âm khác lớp. Thay ảnh nguồn bằng các ảnh đúng lớp khác làm tỷ lệ thắng giảm 14,79 điểm với bản đồ đã trừ trung bình, giảm 1,26 với FP. Chênh 13,53 [12,15, 14,93]. Đây là hiệu ứng trên bộ so sánh đã chọn. Không suy ra mọi phương pháp hình học đều thất bại. Các CI lấy mẫu lại lớp truy vấn và giữ cố định nhóm ảnh âm.

[P587](d587.csv) giữ trung bình vẫn chỉ đạt 73,17% trên ảnh đúng lớp khác nguồn. [P588](d588.csv) attention đạt 90,53%, trọng số đều đạt 69,10%. [P589](d589.csv) bảo toàn trọng số theo khoảng cách đến tâm còn 85,26%. [P590](ab590.csv) bỏ phần ưu tiên theo quỹ đạo làm mAP mẫu giảm xuống 30,96 / 35,05. Loại.

## Vì sao D chưa đạt

[P577](d577.csv) chia lớp tham chiếu thành hai nửa. 128 trục đầu của biến thiên cùng nguồn đo trên một nửa chứa 83,93% độ phân tán giữa các tâm lớp ở nửa kia khi lấy trung bình hai chiều. Loại trục này đồng thời xóa tín hiệu phân biệt lớp. P578 ước lượng hệ số lặp lại bằng hiệp phương sai hai bản vẽ trên mỗi trục PCA chia phương sai, chặn trong [0,1]. So với cặp tráo cùng lớp tăng 11,96 / 12,81 nhưng vẫn thua DD. P579 cân bằng phổ của toán tử co. Cặp thật chỉ hơn cặp tráo 0,35 / 0,30 và thua xếp theo phương sai 0,13 / 0,67. Bác bỏ tuyên bố cặp thật là nguyên nhân của mức tăng 12 điểm. Đây là phép ước lượng đóng trên dữ liệu có liên kết nguồn, không đưa vào bảng zero-data.

## P597 · Dao động của từ trong các cặp tham chiếu

Phương sai logit giữa hai sketch cùng nguồn đo trên 83 lớp tham chiếu tương quan hạng 0,995 với ghép sai nguồn trong cùng lớp. Trừ nửa phương sai ước lượng trước softmax làm thay đổi mAP −0,91 [−1,54, −0,32] / −0,23 [−1,74, +1,81]. Đổi sang cặp thật từ đối chứng tráo cùng phân bố hệ số chỉ thay đổi +0,048 / −0,003 điểm. Loại. Thống kê dao động theo từ chưa xác định được thông tin riêng của từng nguồn. Xem [bảng D](d597.csv) và [kế hoạch](p597.md). Thử tiếp độ nhất quán của bộ phận giữa các vật thể khác nhau trong cùng lớp thay vì đối sánh cứng tọa độ ảnh nguồn.

## P598 · Vị trí có thể hoán đổi

So khớp moment bậc hai trên 83 lớp tham chiếu, không dùng tọa độ để so từng patch. Tỷ lệ thắng trên ảnh đúng lớp khác nguồn đạt 92,44%, hơn trung bình có trọng số 1,91 điểm [1,14, 2,74] nhưng chênh −0,21 [−0,91, +0,54] so với FP. Không vượt tiêu chí. [Kết quả](d598.csv) chỉ là chẩn đoán. Kiểm tra tiếp vai trò liên kết cặp bằng toàn bộ tập tham chiếu.

## P599–P601 · Sai lệch gắn với ảnh nguồn

83 lớp tham chiếu, 1.328 ảnh nguồn, 2.656 sketch. Trong 760 lượt DD có AP <20, bản vẽ thứ hai cùng nguồn đạt AP ≥80 ở 15,39%, so với 23,19% khi ghép bản vẽ nguồn khác cùng lớp. Chênh −7,80 [−10,81, −5,20] điểm phần trăm. Hai bản cùng nguồn cũng có xác suất chọn cùng lớp sai cao hơn 5,69 điểm trong toàn bộ lượt DD. Ghép điều kiện khó trên cả hai nhánh và hai bản vẽ còn 297 lượt, chênh FP trừ DD về phần tăng xác suất cùng lớp sai +1,72 [−3,34, +6,94]. Chưa thể kết luận ngôn ngữ khắc phục nhầm lẫn do cùng nguồn. Không giả định các bản vẽ cùng nguồn có người vẽ khác nhau. Tiếp theo kiểm tra xem tín hiệu nhầm lẫn có hiện diện ở photo trước khi được vẽ không. [Kết quả ghép](d601.csv).

## P602–P603 · Sự đồng thuận giữa hai bản vẽ và ảnh nguồn

Trong 83 lớp tham chiếu, DD trùng lớp sai nổi trội với ảnh nguồn ở 31,74% lượt, so với 29,70% khi thay bằng ảnh khác cùng lớp, chênh 2,04 [1,15, 2,94] điểm phần trăm. P602 tính sau chấm trên 50 ảnh sai đầu tiên. Đây là bằng chứng liên hệ với ảnh nguồn. Không suy ra mọi lỗi này có trước khi vẽ. [Bảng P602](d602.csv).

P603 lấy độ chồng lấp của ba phân bố trên 1.328 nguồn tham chiếu theo từng từ. Tăng trọng số cho từ đồng thuận đạt 75,08 / 72,99 so với DD 76,42 / 74,51. Chênh so cặp tráo cùng lớp, cùng phân bố hệ số là −0,085 [−0,344, +0,162] / −0,006 [−0,464, +0,446]. Loại. [Bảng P603](d603.csv). Kiểm tra tiếp liệu bằng chứng phân biệt được nhiều vật thể khác nguồn trong một lớp có giá trị hơn đồng thuận cùng nguồn. Không dùng cặp ở tập đánh giá lúc suy luận.

## P604–P605 · Đồng thuận có thể thiếu tính phân biệt

Trong hai nửa lớp tham chiếu P604, trọng số P603 có tương quan hạng 0,442 và 0,426 với khối lượng trùng từ giữa lớp khác nhau. Tỷ số khối lượng ghép đúng lớp khác nguồn với ghép sai giảm từ 180,69 xuống 116,21 và từ 129,15 xuống 90,76. Đây là chẩn đoán theo khối lượng, không phải mAP. P605 hiệu chỉnh đồng thuận theo kỳ vọng tráo độc lập trên 1.328 nguồn, vẫn đạt 75,05 / 72,92 so với DD 76,42 / 74,51. Chênh −1,37 [−2,46, −0,36] / −1,59 [−3,50, +0,24]. Loại cách gán trọng số từ cố định này. Không dùng nhãn hay liên kết nguồn của tập đánh giá khi chấm. Tiếp theo kiểm tra trực tiếp khả năng chuyển tín hiệu giữa các vùng tương ứng khác nguồn, giữ cấu trúc head của FP. [P604](d604.csv) và [P605](d605.csv).

## P606–P608 · Trọng số thiệt hại AP trên tập tham chiếu

Trong các cặp DD xếp ngược, cả bản vẽ thứ hai lẫn photo nguồn sửa đúng 64,91% khi đếm cặp (P606). Khi mỗi ảnh sai đứng trước ảnh đúng thứ r nhận trọng số 1/(16r), các cặp đó chiếm 57,25% tổng phần AP mất. P607 kiểm chứng tổng đúng từng truy vấn. Với cùng cặp đảo nghiêm ngặt và loại quan hệ tự truy hồi khỏi thống kê, bạn vẽ cùng nguồn sửa 64,54% phần thiệt hại, đối chứng khác nguồn cùng lớp sửa 71,05%. Chênh −6,51 [−7,80, −5,24] điểm phần trăm. Phiên bản d608v sửa mẫu số của đường chéo trọng số 0, qua kiểm tra trực tiếp. [P607](d607.csv), [P608](d608.csv). Chưa thể suy diễn sang hai split.

## P612 · Độ lặp lại ở từng photo

Dùng 1.328 cặp tham chiếu tách lớp ước lượng căn trung bình tích điểm của hai bản vẽ với một photo. Chia điểm DD cho đại lượng này trước khi xếp hạng. Trên mẫu 40 sketch mỗi lớp, thay đổi −1,68 [−5,08, +1,45] / −0,20 [−6,12, +5,01]. So với tráo cặp cùng lớp, chênh +0,14 / −1,12. Các khoảng tin cậy chứa 0. Loại theo ngưỡng đã chốt. Xem [kế hoạch](p612.md) và [kết quả](d612.csv). Không kết luận mọi cách dùng tham chiếu đều thất bại.
