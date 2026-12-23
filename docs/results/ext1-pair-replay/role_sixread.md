# Các cặp sai còn tồn tại qua sáu lần đọc

Sketchy Ext‑1 phát triển, 14.179 truy vấn và 17.100 ảnh kể cả trùng. [Mã kiểm tra](../../../experiments/ext1_pair_replay/role_sixread_report.py) · [Số liệu](role_sixread.txt) · [Phân tích trước và sau MLP](role_timeanchor.md). B1, W₀ và Z dùng cùng sketch như đầu đọc gốc. Mỗi đầu đọc chấm hai lần, với CLS photo trước và sau MLP cuối. Tính phần mất AP do từng cặp ảnh âm đứng trước ảnh dương, theo hạng của ảnh dương ở đầu đọc cuối được xét. Các đầu đọc có chung CLIP nên không phải sáu quan sát độc lập. Khoảng tin cậy 95% trên 5.000 lượt bootstrap theo 25 lớp, seed 42.

| Phần mất AP | B1 | Z |
|---|---:|---:|
| Tổng |31,20|24,90|
| Sai ở ba đầu đọc sau MLP |7,40|9,15|
| Sai cả sáu lần |5,64|6,93|
| Tỷ lệ còn sai trong phần chung của ba đầu đọc |76,29% [72,63, 78,97]|75,81% [72,05, 79,00]|

Ở Z, 6,93 điểm này chiếm 27,85% tổng phần mất AP. Bỏ lần lượt một lớp cho tỷ lệ còn sai trong phần chung từ 75,20% tới 76,88%. Việc lỗi tồn tại qua hai thời điểm đọc photo không xác định lỗi xuất phát từ sketch, photo hay biểu diễn ngôn ngữ.

[Đối chứng theo truy vấn](role_sixvisual.txt) · [Mã](../../../experiments/ext1_pair_replay/role_sixvisual_report.py). Ghép 14.154 cặp sketch liền nhau sau sắp xếp theo AP trong từng lớp, chọn phía có phần mất chung lớn hơn. AP Z chênh tuyệt đối trung bình 0,167 điểm. AP pure visual zero-data 69,159 thấp hơn 1,436 [0,584, 2,340] điểm ở phía đó. Khi chỉ lấy cặp gần nhất ở từng nguồn đủ hai sketch, AP visual thấp hơn 1,677 [0,983, 2,444] trên 2.499 nguồn. Vẫn còn chênh AP Z có hướng 0,337. Bản lưu 69,389 có trường seen = 4096 và được báo riêng, hai mức chênh là 0,997 và 1,161. Các kết quả chưa chứng minh lỗi trùng ở cùng cặp photo.

[Thiết kế phép đếm trực tiếp](role_seven-plan.md) · [Mã GPU](../../../experiments/ext1_pair_replay/role_bseven.py) · [Kiểm tra CPU](../../../experiments/ext1_pair_replay/role_seven_report.py). Đã đối chiếu bộ đếm với liệt kê trực tiếp 480 truy vấn giả lập. [Kết quả trực tiếp trên Ext‑1](role_seven.md).

[Kiểm tra lỗi lặp lại ở pure visual zero-data](role_sixpeer.txt) · [Mã phân tích](../../../experiments/ext1_pair_replay/role_sixpeer_report.py). Ghép bản vẽ cùng nguồn như trên, dùng bảng lỗi visual lưu từ trước. Với từng cặp photo do pure visual xếp sai, xem thứ tự khi truy vấn bằng chính ảnh nguồn và khi truy vấn bằng một bản vẽ khác cùng nguồn, lấy trung bình qua các bản vẽ khác. Đây chỉ là thống kê sau chấm. Không dùng truy vấn khác để sửa biểu diễn.

| Cách chọn cặp sketch gần nhất cùng nguồn | Chênh phần mất AP visual | Phần do ảnh nguồn và bản vẽ khác đều xếp đúng | Phần này sau trừ tỷ trọng thường gặp theo nguồn [CI95] |
|---|---:|---:|---:|
| Theo AP B1 |1,923|1,991|0,675 [0,335, 1,042]|
| Theo AP Z |1,677|1,296|0,192 [−0,139, 0,560]|

Tỷ trọng tham chiếu của một nguồn bằng tổng chi phí nhóm này chia tổng mất AP trên mọi bản vẽ của nguồn. Các nhóm còn lại có thể đóng góp âm. Chưa đủ bằng chứng cho kết luận nhóm này chịu trách nhiệm đặc biệt ở cả hai hệ. Kiểm tra có tính thăm dò và các phép ghép còn chênh AP ở baseline. Metadata của bản lưu ghi số ảnh seen cho lần chạy, không xác định riêng mức ảnh hưởng của từng ảnh seen tới vector.
