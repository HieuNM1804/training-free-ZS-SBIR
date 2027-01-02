# Đĩa bán kính cố định đạt gần như cùng điểm với độ bao quanh liên tục

[Thiết kế daa4c624](OPEN_DISTANCE_PROTOCOL.md) · [Mã hóa acf0eea7](patchstudy/open_encode.py) · [Chấm 86bdf284](patchstudy/open_eval.py) · Mã hóa [1](patchstudy/open_encode_1.json), [2](patchstudy/open_encode_2.json) · Chấm [1](patchstudy/open_eval_1.json), [2](patchstudy/open_eval_2.json)

**Dừng phát triển độ bao quanh liên tục như một đóng góp chính.** So với đĩa cố định, chênh +0,12 [−0,05, 0,33] / +0,16 [−0,28, 0,62] điểm toàn tập. Trong nhóm đa số xám ở vùng hở, không có chênh lệch rõ trên cả hai split với phép đảo theo cùng khoảng cách đến nét. Đây là thiếu bằng chứng vượt đối chứng, chưa phải kiểm định tương đương.

| Biến thể | Ext-1 mAP@all / P@100 / trắng % / hạng đầu TB | Ext-2 mAP@200 / P@200 / trắng % / hạng đầu TB |
|---|---|---|
|FP|69,16 / 76,85 / 3,51 / 38,05|64,69 / 61,53 / 2,60 / 21,01|
|P376|76,44 / 82,22 / 7,03 / 74,09|75,32 / 73,29 / 5,29 / 38,08|
|Chỉ bản tô|75,72 / 82,02 / 6,20 / 58,58|76,89 / 74,81 / 5,48 / 39,61|
|Độ bao quanh liên tục|77,86 / 84,11 / 5,92 / 59,32|78,10 / 76,07 / 4,88 / 34,87|
|Chỉ tô kín|77,46 / 83,59 / 6,23 / 64,47|77,39 / 75,35 / 4,93 / 35,58|
|Đảo trong nhóm d²|77,51 / 83,72 / 6,03 / 61,16|77,78 / 75,77 / 4,77 / 34,58|
|Tráo trong nhóm d²|77,41 / 83,54 / 6,26 / 62,66|77,68 / 75,68 / 4,73 / 34,07|
|San đều trong nhóm d²|77,59 / 83,79 / 6,16 / 62,73|77,36 / 75,34 / 4,96 / 35,37|
|San đều mọi vùng hở|77,53 / 83,67 / 6,28 / 64,74|77,44 / 75,42 / 4,97 / 35,54|
|Đảo khi cùng d² và patch|77,71 / 83,99 / 6,04 / 61,47|78,00 / 76,00 / 4,75 / 34,62|
|Đĩa bán kính 4|77,74 / 83,95 / 5,95 / 61,63|77,94 / 75,95 / 4,80 / 35,04|
|Làm dày nét|76,00 / 81,86 / 7,12 / 78,31|75,09 / 73,07 / 5,48 / 39,19|
|Lật ngang|77,37 / 83,32 / 6,74 / 69,96|76,25 / 74,28 / 4,84 / 36,11|

Sau dòng thứ ba, mọi dòng đều lấy trung bình điểm P376 của hai bản gốc và biến đổi. Chỉ tính một sketch tại một thời điểm, chỉ mục từng photo giữ nguyên. Tỷ lệ trắng tính trên 200 ảnh đầu. Đĩa xét tâm thỏa d≥4 và b<4, với d là khoảng cách tới nét, b là độ rộng đường thoát theo [định nghĩa trước](SKETCH_CLOSURE_PROTOCOL.md). Dùng thêm vùng kín như cũ. Đây chỉ là mô phỏng điều kiện đĩa mắc kẹt, không tái hiện quy trình phân đoạn của [Zhang và cộng sự](https://cg.cs.tsinghua.edu.cn/papers/TVCG_2009_cartoon.pdf).

## Phân biệt vị trí, lượng tô và khoảng cách

Chỉ phá quan hệ giữa lượng tô và đường ra mép trên các pixel trắng tuyệt đối bên ngoài miền kín. Nhóm theo d² nguyên, tách riêng mỗi sketch. Trên 4.604 / 4.578 sketch có đa số xám ở vùng hở, tỷ lệ xám vùng hở đổi chỗ đo bằng nửa chuẩn L1 chia lượng xám vùng hở. Đảo theo d² chuyển 64,17% / 64,00%, tráo chuyển 69,77% / 69,89%, đảo với cùng patch chuyển 27,62% / 28,81%. Khóa mọi pixel khác. Sai lệch trung bình lượng xám mỗi ảnh dưới 10⁻⁷. Bản đĩa và bản làm dày nét là hai đối chứng không khớp lượng xám.

| Tô liên tục trừ đối chứng, mAP trên nhóm đa số xám ở vùng hở | Ext-1 | Ext-2 |
|---|---|---|
|Đảo trong nhóm d²|+0,83 [0,26, 1,43]|+0,70 [−0,82, 2,30]|
|Tráo trong nhóm d²|+0,95 [0,24, 1,60]|+0,85 [−1,06, 2,73]|
|San đều trong nhóm d²|+0,63 [−0,17, 1,48]|+1,86 [0,52, 3,51]|
|San đều mọi vùng hở|+0,75 [0,05, 1,58]|+1,58 [0,50, 2,76]|
|Đảo khi cùng d² và patch|+0,31 [−0,08, 0,65]|+0,20 [−0,69, 1,08]|
|Đĩa bán kính 4|+0,24 [−0,24, 0,81]|+0,36 [−0,72, 1,56]|
|Làm dày nét|+1,47 [0,34, 2,67]|+2,05 [−0,09, 4,18]|

Tỷ lệ xếp ảnh đúng trên ảnh sai so phép đảo cùng d² chỉ chênh +0,01 [−0,25, 0,25] / +0,01 [−0,33, 0,35] điểm phần trăm trên cùng nhóm. Với cùng d² và cùng patch, mAP trên toàn tập chênh +0,15 [−0,03, 0,31] / +0,10 [−0,26, 0,44]. Không suy ra cơ chế cần đúng pixel trong từng patch. Tập trung xử lý khai thác tín hiệu từ bản tô cần tách nguyên nhân của cải thiện khỏi tác dụng của trung bình hai bản.

## Tái lập

Bootstrap 10.000 lần ghép lớp seed 42, không hiệu chỉnh nhiều phép. Cùng evaluator, giữ bản trùng. A100, 10 worker nạp ảnh, 8 worker chấm. Chạy open_encode.py rồi open_eval.py sau [lượt đối chứng](SKETCH_CLOSURE_RESULTS.md) từ thư mục đầu ra trên training-free.ipynb. Lặp lại năm hàng chung lệch dưới 0,0001 mAP. Sai số vector Q ≤ 1,20 × 10⁻⁷, lỗi lớn nhất khi dựng lại từ pixel, thay batch query, thêm photo đứng đầu, đảo, nhân đôi, thêm bớt trên 12 cặp mỗi split dưới 9,05 × 10⁻⁷. Tám hàng đối chiếu KD-SBIR sai lệch từng truy vấn dưới 0,000022 điểm. Không dùng TU-Berlin.
