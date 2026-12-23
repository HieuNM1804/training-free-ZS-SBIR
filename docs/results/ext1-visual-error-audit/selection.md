# Từ một biên trung bình rộng hơn đến thứ hạng tệ hơn

[Phép đọc bộ nhớ cố định](writer-results.md) làm **tăng** biên cosine trung bình giữa photo cùng lớp khác nguồn và photo sai lớp từ 0,32657 lên 0,42211, chênh +0,09554 [0,03731, 0,15252]. Trong khi đó, mAP **giảm** từ 69,159 xuống 47,332. Phân tích sau khi xếp hạng này xem xét giới hạn của biên trung bình khi đánh giá retrieval theo lớp.

## Các mục bộ nhớ được sử dụng ra sao?

Đánh số cố định 3.072 hướng ghi theo cột trọng số MLP. Lựa chọn của một ảnh là chỉ mục có xác suất lớn nhất trước phép chiếu trở lại 512 chiều. Không có trường hợp hòa ở vị trí lớn nhất. Đây là cách phân nhóm hậu nghiệm. Thuật toán ban đầu vẫn sử dụng cả phân bố mềm.

| Bộ nhớ và miền | Số mục từng đứng đầu | Tỷ lệ ảnh chọn mục phổ biến nhất | Số mục hiệu dụng theo tần suất đứng đầu | Số mục hiệu dụng trung bình của một ảnh |
|---|---:|---:|---:|---:|
| CLIP, sketch | 537 | 12,06% | 28,08 | 48,93 |
| CLIP, photo | 599 | 9,96% | 31,47 | 28,37 |
| Xoay, sketch | 1.131 | 2,87% | 158,21 | 1.174,62 |
| Xoay, photo | 1.506 | 1,80% | 243,54 | 1.148,32 |

Hai cột cuối cùng cùng dùng nghịch đảo tổng bình phương các xác suất. Cột áp chót tính trên phân bố của lựa chọn top-1 trong cả miền. Cột cuối tính trên phân bố mềm từng ảnh rồi lấy trung bình.

Khi so ở hai nhóm tách rời, cùng lớp nhưng khác nguồn, bộ nhớ gốc có xác suất hai sketch cùng lựa chọn 35,36%, hai photo 54,99% và sketch–photo 35,47%. Trung bình trong miền trừ chéo miền là 9,70 điểm phần trăm [5,84, 14,20]. Khi thay bằng một ma trận xoay trực giao cố định, ba con số giảm còn 7,41%, 6,76%, 2,88%. Xoay giữ nguyên mọi góc nội tại của bộ nhớ. Do điểm mAP giữa hai cách đọc có khoảng chênh chứa 0, không thể dùng chênh lệch xác suất trùng mục này để khẳng định lợi thế về mAP.

## Thay đổi trên cùng truy vấn

| Nhóm truy vấn | Số lượng | mAP fixed-prefix | mAP bộ nhớ | Δ mAP [95%] |
|---|---:|---:|---:|---:|
| Sketch và ảnh nguồn cùng mục | 5.420 | 85,46 | 70,16 | −15,29 [−24,98, −6,97] |
| Khác mục | 8.759 | 59,07 | 33,20 | −25,87 [−30,69, −20,62] |
| Sketch có xác suất lớn nhất ≥ 0,99 | 1.414 | 81,87 | 72,05 | −9,82 [−24,80, −3,13] |
| Xác suất lớn nhất dưới 0,99 | 12.765 | 67,75 | 44,59 | −23,16 [−28,87, −17,58] |

Hai cặp hàng là hai cách chia khác nhau. Chênh lệch dùng đúng danh sách truy vấn trong hàng. Nhóm trên 0,99 có mức AP gốc cao hơn và chỉ có mặt ở 20/25 lớp. Không thể quy mức giảm AP cho việc xác suất cao đơn thuần. Đối chứng xoay không có truy vấn nào trên ngưỡng đó.

Trong 6.845/14.179 truy vấn, biên cosine trung bình tăng nhưng AP giảm. Tỷ lệ 48,28% [39,88, 56,40] này cho thấy nghịch lý vẫn hiện diện khi đối chiếu từng truy vấn. Nhóm đó đóng góp −8,66 điểm vào mức thay đổi chung −21,83. Nhóm có cả biên và AP giảm gồm 5.532 truy vấn, đóng góp −14,42 điểm. Hai nhóm còn lại có AP tăng. Xem [bốn trường hợp](margin-signs.csv).

## Mức mất AP đến từ đâu?

Với mỗi sketch, xét mọi cặp photo đúng và sai lớp trong danh sách chuẩn. Phân nhóm theo việc lựa chọn top-1 của từng photo có trùng với sketch hay không. Giữ **cùng phân nhóm của bộ nhớ** khi tính chi phí của cả fixed-prefix lẫn bộ nhớ. Nếu photo sai đứng trước photo đúng có hạng r và truy vấn có P photo đúng, chi phí của cặp là 1/(P × r). Tổng chi phí đúng bằng 1−AP.

| Photo nào trùng lựa chọn của sketch | Tỷ trọng số cặp | Bị đảo ở fixed-prefix | Bị đảo ở bộ nhớ | Δ điểm AP mất [95%] |
|---|---:|---:|---:|---:|
| Không ảnh nào | 65,07% | 8,84% | 21,31% | **+16,00 [11,35, 21,20]** |
| Chỉ photo sai | 0,72% | 37,93% | 96,71% | +2,53 [0,47, 5,44] |
| Chỉ photo đúng | 33,34% | 0,42% | 0,15% | −1,26 [−2,37, −0,36] |
| Cả hai | 0,87% | 12,42% | 40,20% | +4,55 [1,28, 8,61] |
| Tất cả | 100% | 6,28% | 14,97% | **+21,83 [16,32, 27,62]** |

**Ảnh đúng chọn khác mục bị tụt hạng nhiều hơn.** Cộng hai hàng đầu, các cặp mà photo đúng chọn mục khác sketch chiếm 65,79% số cặp, nhưng chịu 18,53 điểm, tức 84,89% [70,99, 97,70] mất mát tăng thêm. Tỷ lệ bị đảo trong nhóm này tăng 12,98 điểm phần trăm [10,41, 15,64]. Nhóm còn lại tăng 0,44 [−0,09, 1,13]. Chênh lệch giữa hai mức tăng là +12,54 [9,94, 15,26]. Phép so sánh này chia số cặp bị đảo cho số cặp đủ điều kiện riêng từng nhóm, cân bằng trọng số theo truy vấn trước khi lấy tỷ số. Không coi từng cặp là quan sát độc lập.

**Không chỉ do một số ảnh sai trùng mục.** Các cặp chỉ có photo sai trùng mục bị đảo gần như toàn bộ. Tuy nhiên nhóm đó hiếm. Hai nhóm có photo sai trùng mục cộng lại chỉ gây +7,08 [2,53, 12,46] điểm mất thêm. Nhóm lớn nhất về chi phí là nơi cả hai photo đều chọn khác sketch. Hai tổng 18,53 và 7,08 có phần giao, không cộng hai tổng này.

## Ảnh đúng bị đẩy xuống ở mức thu hồi nào?

Chia theo vị trí của photo đúng thứ j trong tập P photo đúng của mỗi truy vấn. Ở bốn khoảng bằng nhau của j/P, mất AP tăng lần lượt +5,21, +5,88, +5,71 và +5,02 điểm. Hiện tượng xảy ra ở cả đầu và cuối danh sách ảnh đúng. Khi lần theo cùng ID photo giữa hai danh sách, thay đổi số ảnh sai đứng trước góp +37,92 điểm [28,64, 47,48] và thay đổi số ảnh đúng đứng trước góp −16,10 [−20,61, −11,88]. Đây là hai vế của một đồng nhất thức theo thứ hạng, không phải hai tác động nhân quả độc lập.

**Giới hạn của kết luận.** Độ lớn của biên cosine có thể tăng do một nhóm ảnh đúng được kéo tới rất gần trong khi nhiều ảnh đúng khác bị xếp thấp. Có thể đồng thời có nhiễu nền, góc nhìn và tính đa nghĩa của hướng ghi. Không đo được nội dung cụ thể của từng neuron từ các chỉ số này. Tất cả phân nhóm xảy ra sau khi tạo biểu diễn và chấm, không có lựa chọn theo nhãn hoặc nguồn ở lúc truy hồi. Bootstrap theo 25 lớp, seed 42, 5.000 lượt. Các đối chiếu về tỷ trọng và dấu bổ sung là thăm dò.

[Thiết kế đo lựa chọn](selection-protocol.md) · [Thiết kế phân bổ AP](loss-change-protocol.md) · [Độ tập trung](selection.csv) · [Trùng hướng theo nguồn](selection-agreement.csv) · [Tách nguồn](selection-halves.csv) · [Theo truy vấn](selection-subsets.csv) · [Theo cặp](loss-change.csv) · [Hạng](loss-ranks.csv) · [Tần suất đã chia cho quy mô nhóm](pair-exposure.csv)
