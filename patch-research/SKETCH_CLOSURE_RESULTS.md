# Xử lý vùng hở có ích, vị trí chính xác trong patch chưa được xác nhận

[Thiết kế cca7bdd5](SKETCH_CLOSURE_PROTOCOL.md) · [Đảo thứ tự pixel](SKETCH_CLOSURE_COORDINATES.md) · [Mã hóa c9314347](patchstudy/closure_encode.py) · [Chấm f63ccda8](patchstudy/closure_eval.py) · Mã hóa [1](patchstudy/closure_encode_1.json), [2](patchstudy/closure_encode_2.json) · Đánh giá [1](patchstudy/closure_eval_1.json), [2](patchstudy/closure_eval_2.json)

Trên hai split, kết quả lặp lại của [đối chứng hai bản](FILL_CHOICE_RESULTS.md) là **77,86 / 78,10**. Đóng góp tăng thêm so P376 là **1,42 / 2,78** điểm. Chỉ riêng dùng độ bao quanh liên tục thay cho tô kín tuyệt đối cho **0,40 / 0,71** điểm. Chưa đủ chứng cứ cho cả mức tăng lớn riêng từ xử lý khe hở lẫn nhận dạng chính xác các pixel bên trong vật thể.

## So sánh cùng chi phí

Sau ba dòng đầu, mọi dòng đều lấy trung bình hai điểm P376 của một sketch và bản biến đổi. Photo dùng B và cùng từ vựng cố định. Bản tô chỉ chạm vào pixel trắng hoàn toàn. Các phép tráo giữ chính xác đa tập xám trên miền trắng. Trắng trong bảng là phần trăm truy vấn có 0 ảnh đúng trong 200 ảnh đầu.

| Bản biến đổi | Ext-1 mAP@all / P@100 / trắng / hạng đầu TB | Ext-2 mAP@200 / P@200 / trắng / hạng đầu TB |
|---|---|---|
|FP|69,16 / 76,85 / 3,51 / 38,05|64,69 / 61,53 / 2,60 / 21,01|
|P376|76,44 / 82,22 / 7,03 / 74,09|75,32 / 73,29 / 5,29 / 38,08|
|Tô liên tục một bản|75,72 / 82,02 / 6,20 / 58,58|76,89 / 74,81 / 5,48 / 39,61|
|Tô liên tục|77,86 / 84,11 / 5,92 / 59,32|78,10 / 76,07 / 4,88 / 34,87|
|Tô kín tuyệt đối|77,46 / 83,59 / 6,23 / 64,47|77,39 / 75,35 / 4,93 / 35,58|
|Tô sát nét|74,22 / 80,20 / 8,33 / 89,93|73,51 / 71,78 / 5,78 / 41,66|
|Đảo vị trí pixel trắng|76,29 / 82,45 / 6,86 / 75,02|75,63 / 73,41 / 5,14 / 36,78|
|Tráo trong từng patch|77,26 / 83,45 / 6,43 / 63,79|77,18 / 75,12 / 5,03 / 35,11|
|Tráo toàn ảnh|76,59 / 82,50 / 6,93 / 66,39|75,97 / 73,98 / 5,18 / 36,41|
|San đều từng patch|77,33 / 83,40 / 6,33 / 67,34|76,43 / 74,35 / 5,29 / 38,79|
|San đều toàn ảnh|76,57 / 82,41 / 7,15 / 75,98|75,36 / 73,37 / 5,33 / 38,24|
|Lật ngang|77,37 / 83,32 / 6,74 / 69,96|76,25 / 74,28 / 4,84 / 36,11|

| Tô liên tục hai bản trừ từng dòng, mAP và CI 95% | Ext-1 | Ext-2 |
|---|---|---|
|FP|+8,70 [6,07, 11,46]|+13,41 [9,00, 17,94]|
|P376|+1,42 [0,37, 2,76]|+2,78 [1,17, 4,51]|
|Tô liên tục một bản|+2,14 [0,84, 3,35]|+1,21 [−0,30, 2,62]|
|Tô kín tuyệt đối|+0,40 [0,15, 0,68]|+0,71 [0,28, 1,17]|
|Tô sát nét|+3,64 [1,66, 5,90]|+4,59 [2,07, 7,24]|
|Đảo vị trí pixel trắng|+1,57 [0,09, 3,04]|+2,47 [0,02, 5,14]|
|Tráo trong từng patch|+0,60 [−0,06, 1,30]|+0,92 [−0,43, 2,25]|
|Tráo toàn ảnh|+1,27 [0,21, 2,55]|+2,13 [−0,22, 4,89]|
|San đều từng patch|+0,53 [0,11, 0,99]|+1,67 [0,61, 2,71]|
|San đều toàn ảnh|+1,29 [0,22, 2,65]|+2,74 [1,24, 4,42]|
|Lật ngang|+0,49 [−0,57, 1,82]|+1,84 [0,29, 3,58]|

## Vùng hở

Lấy g là tổng lượng xám khi tô theo độ bao quanh, c là lượng tô nếu chỉ chấp nhận vùng kín tuyệt đối. Miền hở đóng góp hơn nửa khi g > 2c. Phân nhóm sau khi chấm, không dùng nhãn để tạo hình. Cả hai cách tô trùng nhau khi g = c. Ghép theo lớp và dùng 10.000 mẫu bootstrap với seed 42, không hiệu chỉnh nhiều phép thử.

| Nhóm sketch | Số lượng 1 / 2 | Chênh mAP tô liên tục trừ kín Ext-1 | Ext-2 |
|---|---|---|---|
|Đa số xám ở vùng hở|4604 / 4578|+0,93 [0,32, 1,70]|+1,68 [0,64, 2,84]|
|Còn lại có tô|9509 / 8107|+0,15 [−0,00, 0,34]|+0,17 [−0,01, 0,34]|
|Không có tô|66 / 9|0,00 [0,00, 0,00]|0,00 [0,00, 0,00]|
|Chỉ có tô vùng hở|1212 / 1114|+1,33 [0,27, 2,73]|+1,71 [0,52, 3,24]|
|Chỉ có tô vùng kín|4011 / 3396|0,00 [0,00, 0,00]|0,00 [0,00, 0,00]|

Hai hàng cuối là tập con. Trong nhóm đa số xám ở vùng hở, tỷ lệ cặp đúng–sai được xếp đúng thứ tự (mỗi sketch một phiếu, phá hòa như evaluator) tăng 0,37 [0,12, 0,70] / 0,33 [0,06, 0,63] điểm phần trăm. So tráo trong từng patch, mAP trong nhóm đó chỉ hơn 0,27 [−0,30, 0,83] / 0,40 [−1,20, 2,12]. Tô liên tục và chỉ tô kín khác cả **lượng** lẫn **vị trí** xám. Cần tách việc tô thêm khỏi khả năng giải quyết khe hở. Không dùng kết quả này để khẳng định bước tô đã suy ra đúng đường biên.

Trên nhóm FP mạnh và P376 trắng, tô liên tục một bản phục hồi 96/217 và 58/161 truy vấn vượt mốc ngẫu nhiên. Trung bình hai bản chỉ phục hồi 54/217 và 26/161 nhưng giữ 42/51 và 82/91 ở chiều ngược lại so với 32/51 và 73/91 của một bản tô. Toàn tập, tỷ lệ trắng so P376 giảm 1,11 [0,47, 1,87] / 0,40 [−0,18, 1,01] điểm phần trăm.

## Kiểm tra và giới hạn

Tái tạo từ pixel 12 cặp mỗi split, chấm đơn và theo lô, thêm bớt, nhân đôi, đảo ảnh và thay các sketch khác, thêm 12 ứng viên đứng đầu có điểm cao hơn tương ứng. Sai số tuyệt đối lớn nhất kể cả so cache dưới 9,05 × 10⁻⁷ và 4,43 × 10⁻⁷. Tám bảng xếp hạng qua KD-SBIR có sai lệch từng sketch dưới 0,000021 điểm. Bản mã hóa mới so lượt trước lệch tối đa 1,29 × 10⁻⁶ trên tọa độ Q. Seed 42, giữ ảnh trùng. Chạy closure_encode.py rồi closure_eval.py từ thư mục đầu ra trên training-free.ipynb, A100 40 GB, 10 worker nạp ảnh, 8 worker chấm. Dùng đầu vào như [fill_choice](patchstudy/fill_choice.py). Không dùng TU-Berlin.

[Zhang và cộng sự](https://cg.cs.tsinghua.edu.cn/papers/TVCG_2009_cartoon.pdf) đã phân vùng hình hoạt họa bằng cách xét đường đi của đĩa qua khe hở. [Closure-aware Sketch Simplification](https://www.cse.cuhk.edu.hk/~ttwong/papers/sketch/sketch.pdf) đã dùng độ kín trong nhóm nét. Chưa thể nhận việc dùng độ kín hay trung bình hai bản là đóng góp độc lập. Cần so với cách tô bằng đĩa có bán kính cố định, mặt nạ kín, và thay đổi nét với cùng chi phí trước khi đưa ra kết luận mạnh hơn.
