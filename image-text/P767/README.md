# P767–769 · Text làm ổn định phần nào của thứ tự truy hồi?

[Mẫu và tiêu chí P767](plan.md) · [Kết quả](results.csv) · [Đối chứng mọi cặp](p768.md) · [Bảng P768](results768.csv) · [Phân rã](p769.md) · [Bảng P769](results769.csv)

Lấy 20 nguồn mỗi lớp, hai sketch mỗi nguồn, tổng cộng 1.000 và 840 truy vấn phát triển. Chấm mỗi sketch riêng. Ghép bằng nguồn ở evaluator. Giữ đủ gallery. Kết quả P767 và P768 trùng AP, P@200 từng sketch ở cả năm cách. Bootstrap ghép theo cụm lớp 10.000 lần seed 42. Hai split không độc lập. Đây là mẫu giới hạn ở nguồn có từ hai bản vẽ.

Trên đảo chung của bốn cách, đổi bản vẽ làm biến mất nhiều lỗi hơn khi dùng text. So với thay hai ảnh, mức chênh tăng 1,746 [1,125, 2,422] và 0,701 [0,231, 1,212] điểm trọng số AP đối với P376. Không đo số lỗi mới xuất hiện nên không gán là gain.

Trên mọi cặp ảnh đúng khác nguồn và ảnh sai, chỉ báo ảnh sai đứng trước lấy giá trị 0,5 khi hòa. Với từng nguồn và lớp ảnh sai, tách phương sai thành phần do bản vẽ A, cặp ảnh B và tương tác I. Cố định cách đọc ảnh natural ở sketch, DD ở photo. Đơn vị là 100 lần phương sai. Không phải AP.

| Tập | Cách so | A | B | I | Tổng |
|---|---|---:|---:|---:|---:|
| Ext‑1 | cosine | 0,846 | 6,144 | 2,046 | 9,036 |
| Ext‑1 | P376 | 0,747 | 1,678 | 0,957 | 3,383 |
| Ext‑2 | cosine | 0,826 | 6,653 | 2,097 | 9,575 |
| Ext‑2 | P376 | 0,514 | 1,977 | 0,971 | 3,462 |

B giải thích 79,0% [72,0, 87,2] và 76,5% [67,3, 87,3] mức giảm tổng phương sai. A giảm 0,098 và 0,311 nhưng cả hai khoảng chứa 0. Không suy ra text làm sketch kém ổn định. Cũng không thể suy ra B giải thích cùng tỷ lệ tăng mAP. Thứ tự luôn sai cũng có phương sai bằng 0. Chạy report.py, report768.py, report769.py để tái lập.
## P770–772 · Ảnh đúng, ảnh sai và độ sâu xếp hạng

[Phân rã B](p770.md) · [Bảng P770](results770.csv) · [Đổi một ảnh](p771.md) · [Bảng P771](results771.csv) · [Hoán vị lớp](p772.md) · [Bảng P772](results772.csv)

Với P376, phần phương sai riêng của ảnh đúng gấp 2,48 lần phần riêng của ảnh sai ở cả hai tập. Nhưng tại một cặp đã bị đảo và mang trọng số thiệt hại AP, thay đối thủ trong lớp của nó lại dễ làm mất đảo hơn. Chênh lệch giữa đổi ảnh đúng và đổi đối thủ là −1,58 [−2,78, −0,52] điểm khối thiệt hại ở Ext‑1 @all và −16,05 [−21,58, −11,26] ở Ext‑2 @200. Không diễn giải là gain.

Đối chứng hoán vị P772 giữ nguyên hạng và số ảnh của mỗi lớp. Trên Ext‑2 @200 kỳ vọng hết đảo nếu đổi đối thủ khi hoán vị là 18,08 so với 16,50 khi giữ lớp thực, phần chênh 1,58 [1,05, 2,21]. Khi tính @all trên cùng tập, phần chênh là 11,45. Ext‑1 cũng khác giữa @200 và @all, 0,68 so với 8,70. So sánh khác cutoff cần tính ảnh hưởng của số vị trí có thể chiếm đồng thời.
## P773 · Giữ số vị trí khi đo mức tập trung đối thủ

[Thiết kế](p773.md) · [Bảng P773](results773.csv). P772 lấy mẫu lần hai trong toàn bộ lớp của ảnh sai. P773 lấy hai ảnh từ chính các vị trí đứng trên một ảnh đúng. Hai phép đo trả lời hai câu hỏi khác nhau. Với P376, trong top 200 xác suất cùng lớp đối thủ theo trọng số mất AP đạt 65,13% và 68,01%, so với kỳ vọng dưới hoán vị 4,22% và 5,31%. Phủ 97,8% và 99,09% phần mất do đảo nghiêm ngặt khác nguồn. Sau chuẩn hóa theo trần khả thi với cùng số vị trí, mức tập trung top 200 so với toàn bảng cao hơn 10,11 [4,51, 16,24] và 9,34 [4,15, 14,57] điểm phần trăm. Dùng lại một mẫu phát triển. P773 chưa ghép cùng số ảnh sai giữa cosine và text ở mỗi truy vấn. Không kết luận rằng text là nguyên nhân trước khi đối chiếu.
## P774 · Giữ cùng truy vấn và cùng số đối thủ

[Thiết kế](p774.md) · [Bảng P774](results774.csv). Lấy b ảnh sai đứng đầu của mỗi cách, trung bình đều các b từ 2 đến 200. Tính cả khi ảnh sai thứ b ngoài top 200. Chấm mọi ảnh rồi mới nhận diện đối thủ bằng nhãn ở evaluator. Tại cùng truy vấn và b, xác suất cùng lớp giữa hai đối thủ khi dùng P376 là 56,91% và 62,63%, so với 47,30% và 50,43% khi dùng cosine trên đúng hai vector ảnh tương ứng. Tăng 9,60 [4,80, 14,40] và 12,19 [5,58, 18,70] điểm phần trăm. Số ảnh sai trung bình trong top 200 đồng thời giảm từ 64,63 xuống 36,37 và 87,28 xuống 50,66. Đảo cách xử lý hòa làm thay đổi dưới 0,01 điểm phần trăm. DD trên Ext‑1 có khoảng [−2,58, 7,67] nên không đạt tiêu chí tổng quát đã đặt. Không dùng riêng độ tập trung làm mục tiêu vì giảm số ảnh sai có thể tăng độ tập trung. Chạy report774.py trong thư mục P767.
## P775 · So trong từng cặp cùng nguồn

[Thiết kế](p775.md) · [Số liệu](results775.csv). So cùng một phương pháp, cùng nguồn, khác bản vẽ. P376 có 497/500 và 395/420 cặp không hòa về mức tập trung lớp của các ảnh sai. Bản có mức tập trung cao hơn đạt AP thấp hơn trung bình 5,91 [3,18, 8,65] và 5,09 [0,58, 9,34] điểm. Khi chỉ xét 200 ảnh sai đứng đầu, chênh lệch là −6,35 và −4,68. DD chưa tái lập ở Ext‑2 với khoảng [−8,13, +0,56]. Không qua tiêu chí chung cho hai cách đọc. Phép đo dùng nhãn gallery sau chấm và không phân biệt nguyên nhân với hệ quả. Tránh phạt nồng độ từ trong điểm truy hồi, vì cả ảnh đúng có thể phụ thuộc một từ như P559. Phép thử tiếp theo nên kiểm tra dấu hiệu ở từng ảnh khi cùng số lượng từ làm bằng chứng, trước khi thay biểu diễn. Chạy report775.py để tái lập.
## P776–777 · Chênh lệch khi cả hai bản đều có ảnh đúng

[P776](p776.md) · [Kết quả](results776.csv) · [P777](p777.md) · [Trần hậu kiểm](results777.csv). Với 362 cặp Ext‑2 của P376 không hòa về mức độ tập trung và cả hai AP dương, chênh lệch trung bình còn −2,84 [−6,91, 1,31]. Trong mẫu 840 truy vấn Ext‑2, 41 có AP bằng 0, trong đó 30 có ảnh đúng khi thay bằng cosine ảnh natural cùng vector. Thay bằng cosine chỉ tại 41 truy vấn đó đạt 77,47. Dùng bản còn lại của cặp tại 41 ca đạt 79,85. Ngay cả oracle chọn tốt hơn giữa cosine và text ở từng truy vấn chỉ đạt 76,57 và 80,28 trên hai mẫu. Các phép này dùng nhãn hoặc thông tin ghép sau chấm. Không thể sử dụng để truy hồi.
## P778 · Đối chiếu toàn tập

[Khóa trước](p778.md) · [Kết quả](results778.csv). P376 có 671/12.694 sketch Ext‑2 không có ảnh đúng trong top 200. Nếu giữ nguyên các truy vấn khác, cần đưa AP trung bình của nhóm này lên 88,5005 điểm để toàn tập đạt 80. Cho 100 điểm ở mọi ca như vậy chỉ đạt 80,60786. Trên Ext‑1 @all không có AP bằng 0. Nếu được dùng nhãn để chọn các ca có tiềm năng nhất, vẫn cần nâng tối thiểu 527 truy vấn lên tối đa hoặc một tập lớn hơn. Đây là trần hậu kiểm, không phải điểm truy hồi.
## P779–781 · Tín hiệu còn lại khi trượt top 200

[Trần P779](results779.csv) · [Vị trí ảnh đúng](results780.csv) · [Tập trung lớp sai](results781.csv). Ngay cả chọn bốn cách đọc P376 theo AP từng truy vấn cũng chỉ đạt 79,26 / 80,35. Trong 671 truy vấn Ext‑2 trượt top 200, 591 có AP@all cao hơn kỳ vọng khi hoán vị ngẫu nhiên các ảnh sau vị trí 200. 348 đạt gấp đôi kỳ vọng, trong đó 334 có một lớp sai chiếm đa số top 200. Hạng ảnh đúng đầu tiên trung vị 438, tới vị trí 400 mới có 45,31% truy vấn trúng so với 99,97% khi hoán vị. Điều này phù hợp với một khối ảnh cùng lớp đứng sai ở đầu bảng và tín hiệu còn lại sâu hơn. Cosine natural trên chính 334 ca đạt 87,13% truy vấn trúng, AP@200 chỉ 15,61. Đây là nhóm được chọn theo thất bại P376. Không dùng độ phủ để suy ra gain. P780 chấm lại đúng 671 lượt AP bằng 0 và 997 lượt trượt top 200 Ext‑1. Dùng đúng cột @all để đánh giá Ext‑1.
## P782 · Tách softmax hai phía

[Thiết kế](p782.md) · [Bảng](results782.csv). Giữ cố định hai vector ảnh natural và DD. Mẫu phát triển 1.000 / 840 và hai nhóm trượt dùng chung truy vấn nếu trùng, từng lượt độc lập. AP của P376 trùng P767 và P780 ở cả hai tập. Chỉ softmax phía sketch đạt 68,73 / 67,37, chỉ photo đạt 66,46 / 75,14, cả hai đạt 76,18 / 76,85. Thay đổi tỷ lệ không có ảnh đúng trong 200 vị trí đầu do softmax sketch theo trung bình hai thứ tự là +0,65 [−0,75, 1,95] và +0,83 [−0,42, 2,14] điểm phần trăm. Chưa đủ bằng chứng để quy cho sketch. Phần thất bại được chọn từ P376 không dùng để suy ra tác động chung. Chạy `report782.py` từ P767.
## P783 · Giới hạn của chuyển cách so khớp trên nhóm trượt đầu bảng

[Thiết kế](p783.md) · [Kết quả](results783.csv). Giữ nguyên P376 ở mọi truy vấn có ảnh đúng trong top 200. Chọn bằng AP thật giữa P376, cosine và ba phép bỏ softmax trên cùng hai vector cho từng truy vấn còn lại. Ext‑1 có 997 truy vấn thuộc nhóm này, điểm toàn tập @all tăng tối đa 0,336 [0,207, 0,483] lên 76,778. Ext‑2 có 671 truy vấn, điểm toàn tập @200 tăng tối đa 0,991 [0,648, 1,355] lên 76,313. Kết quả này chỉ giới hạn việc chuyển giữa năm thứ tự trong nhóm đó. Trên mẫu 920 cặp nguồn, cho phép chọn trên tất cả truy vấn thì đạt 78,155 và 84,288. Không sử dụng bất kỳ oracle nào để truy hồi. Tất cả số liệu là hậu kiểm. Chạy report783.py trong thư mục P767.
