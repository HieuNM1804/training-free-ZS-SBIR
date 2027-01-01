# Một trọng số FP cố định không thể giữ ít nhất nửa mỗi nhóm lỗi đối nghịch

[Giao thức ecf1bcd4](CONFLICT_BOUNDS_PROTOCOL.md) · [Mã 0e8c7216](patchstudy/conflict_bounds.py) · [Ext-1](patchstudy/conflict_bounds_1.json) · [Ext-2](patchstudy/conflict_bounds_2.json)

Chọn sau chấm hai nhóm theo [quy tắc cố định](DIRECT_GAP_RESULTS.md). A có FP vượt phân vị 95% số trúng ngẫu nhiên, P376 trắng. B có P376 vượt mốc, FP trắng. Mức cần giữ là nhiều ảnh đúng hơn phân vị đó trong 200 vị trí đầu. Với mọi λ dương cố định, chấm log điểm P376 cộng λ nhân cosine FP, **ít nhất một trong hai nhóm có tỷ lệ giữ được mức này không quá 30,88% trên Ext-1 và 31,87% trên Ext-2**. Hai cận áp dụng ngay cả khi được chọn một trọng số riêng cho mỗi split.

| Điều kiện cần | Ext-1 | Ext-2 |
|---|---:|---:|
| Nhóm A, số truy vấn và số lớp | 217 / 22 | 161 / 17 |
| Nhóm B, số truy vấn và số lớp | 51 / 11 | 91 / 8 |
| λ tối thiểu để có cơ hội cứu nửa A, CI 95% | 14,35 [12,46, 16,01] | 16,94 [12,94, 20,33] |
| λ tối đa để có cơ hội giữ nửa B, CI 95% | 6,34 [4,34, 9,02] | 6,93 [3,74, 7,80] |
| Cận trên cho tỷ lệ nhỏ hơn trong hai nhóm | 30,88% | 31,87% |

## Lập luận

Với ảnh đúng i và ảnh sai j đang xếp trên do điểm ngôn ngữ lớn hơn, nếu FP cũng không ưu tiên i thì với mọi λ dương j vẫn đứng trước. Nếu FP ưu tiên i thì λ cần đạt ít nhất tỷ số chênh lệch ngôn ngữ trên lợi thế thị giác. Xem [giao thức](CONFLICT_BOUNDS_PROTOCOL.md) để tính cận theo từng ảnh và từng truy vấn. Cận một chiều còn áp dụng cho phép cộng một hàm không giảm của FP có hệ số Lipschitz cho trước.

Khi ghép tuyến tính, đổi vai hai điểm tương đương thay λ bằng 1/λ. Đảo cận nhóm B cho trần tương ứng. Với mọi λ, đếm tỷ lệ cận dưới của A không lớn hơn λ và tỷ lệ trần của B không nhỏ hơn λ. Lấy tỷ lệ nhỏ hơn trong hai tỷ lệ này, tối đa hóa trên hợp các điểm gãy cho cận ở bảng. Giữa hai điểm gãy các tỷ lệ không đổi, tại điểm gãy tính cả trường hợp hòa thuận lợi. Không dùng các điểm gãy để chọn phương pháp. Hai dãy cận đã sắp có trong JSON để kiểm chứng.

## Kiểm tra bằng xếp hạng

| Hệ số | A có thể / đạt Ext-1 | B có thể / đạt Ext-1 | A có thể / đạt Ext-2 | B có thể / đạt Ext-2 |
|---|---:|---:|---:|---:|
| 2,8249 | 4 / 3 | 39 / 35 | 7 / 7 | 69 / 67 |
| 15,8203 | 118 / 105 | 9 / 8 | 78 / 71 | 16 / 16 |

“Có thể” ở đây nghĩa là chưa bị cận cần loại trừ. Mỗi ô là hai số đếm trong cùng nhóm. Mốc 2,8249 đã dùng trong [phân rã bậc hai](SECOND_ORDER_RESULTS.md). Mốc 15,8203 đến từ 90² / 512. Ở cả hai mốc, kiểm từng truy vấn đều không vi phạm cận. So topk với sắp đủ trên ba truy vấn đầu mỗi nhóm và mỗi split cho kết quả trùng khớp.

| Cấu hình | Ext-1 mAP / P@100 / trắng / hạng đầu | Ext-2 mAP / P@200 / trắng / hạng đầu |
|---|---|---|
| FP | 69,16 / 76,85 / 3,51 / 38,05 | 64,69 / 61,53 / 2,60 / 21,01 |
| P376 | 76,44 / 82,22 / 7,03 / 74,09 | 75,32 / 73,29 / 5,29 / 38,08 |
| λ = 2,8249 | 76,79 / 82,33 / 6,62 / 68,59 | 74,83 / 72,93 / 4,90 / 34,43 |
| λ = 15,8203 | 75,17 / 81,14 / 4,79 / 50,59 | 71,74 / 69,65 / 3,29 / 23,98 |

Hệ số thứ hai đạt +6,01 [4,64, 7,49] / +7,05 [4,82, 9,41] so FP nhưng −1,27 [−2,49, −0,01] / −3,58 [−5,60, −1,65] so P376. Dừng tìm hệ số cố định cho mục tiêu giữ cả hai nhóm.

## Giới hạn

Cận trên là kết quả tất định của các thứ hạng và điểm trên hai tập phát triển. Không phải cận mAP, không bao hàm mọi hàm phi tuyến và không đảm bảo phân biệt A và B từ đầu vào không nhãn. Mỗi nhóm chiếm phần nhỏ của dữ liệu và có phân bố lớp khác nhau. CI cho trung vị cận từ bootstrap 10.000 lần theo các lớp hiện diện trong từng nhóm, seed 42. Chấm qua training-free.ipynb trên A100, FP float32 theo [đối chứng](DIRECT_GAP_RESULTS.md) rồi chuyển sang float64 để cộng và tính cận. Chỉ nạp các embedding có kiểm tra SHA, giữ toàn gallery. Tính cận bằng nhãn sau khi đã chấm toàn bộ bốn cấu hình. Không dùng cận hoặc các ảnh khác để thay đổi điểm từng cặp.
