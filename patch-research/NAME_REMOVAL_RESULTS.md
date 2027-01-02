# Gần 90% lợi ích của tô và lật vẫn còn khi bỏ chính tên lớp

[Thiết kế e534c9d7](NAME_REMOVAL_PROTOCOL.md) · [Chấm điểm 8fb72136](patchstudy/name_removal.py) · [Đếm nghĩa 256c5d39](patchstudy/name_senses.py) · [Ext-1](patchstudy/name_removal_1.json) · [Ext-2](patchstudy/name_removal_2.json) · [WordNet và thống kê](patchstudy/name_senses.json)

**Dừng giải thích bằng từ đa nghĩa.** Với cùng CLIP ViT-B/32, lợi của bốn bản sketch so với P376 là +2,18 [1,12, 3,53] / +3,58 [1,85, 5,44] điểm mAP. Khi evaluator bỏ riêng hạng tử ứng với tên lớp cần tìm, mức lợi còn +1,93 [0,68, 3,39] / +3,28 [1,43, 5,21], tức 88,7% / 91,6%. Chênh hai mức tăng chỉ +0,25 [−0,12, 0,70] / +0,30 [−0,10, 0,73]. Điều này không có nghĩa tên chính không quan trọng. Bỏ nó làm P376 giảm 10,14 / 5,56 điểm. Chỉ riêng lợi ích của biến đổi sketch phần lớn vẫn còn.

## Đối chứng trực tiếp

P376 dùng một sketch Q và một photo B. Bốn bản lấy trung bình đều các phân bố từ của sketch gốc, bản tô, cùng hai bản lật ngang. Đọc ảnh từ đúng checkpoint, từ điển 32.875 từ, hệ số 90. Lưu một vector mỗi photo và không dùng photo khác để tạo chỉ mục hay chấm điểm. Bốn bản là đối chứng mạnh đã thấy trong [thử hướng sáng](SHARED_LIGHT_RESULTS.md). Mức tăng trên nhánh P376 tính từ P376 gốc. [Đối chứng trên FP thuần](MATCHED_BASELINES_RESULTS.md) được chấm riêng. Không nhận việc lấy trung bình làm đóng góp mới.

| Cách chấm | Ext-1 mAP@all / P@100 / trắng % / hạng đầu TB | Ext-2 mAP@200 / P@200 / trắng % / hạng đầu TB |
|---|---|---|
|FP|69,159 / 76,854 / 3,512 / 38,053|64,692 / 61,532 / 2,600 / 21,009|
|P376|76,442 / 82,218 / 7,032 / 74,090|75,322 / 73,286 / 5,286 / 38,084|
|Gốc và tô|77,861 / 84,110 / 5,924 / 59,318|78,098 / 76,071 / 4,884 / 34,870|
|Gốc và lật|77,370 / 83,324 / 6,735 / 69,956|76,254 / 74,283 / 4,845 / 36,109|
|Bốn bản|78,619 / 85,054 / 5,600 / 56,687|78,900 / 76,858 / 4,553 / 32,622|

## Sau khi khóa thứ hạng

Dùng nhãn để bỏ đúng một tích qᵧpᵧ trên mọi cặp cùng truy vấn kể cả photo sai. Không chuẩn hóa lại, không biến đổi những từ khác. Mọi hàng sau chỉ để chẩn đoán.

| Hàng có nhãn | Ext-1 mAP@all / P@100 / trắng % / hạng đầu TB | Ext-2 mAP@200 / P@200 / trắng % / hạng đầu TB |
|---|---|---|
|Bỏ tên, gốc|66,303 / 71,052 / 8,964 / 93,240|69,760 / 66,480 / 6,326 / 45,772|
|Bỏ tên, gốc và tô|67,637 / 72,916 / 7,462 / 73,936|72,315 / 69,062 / 6,042 / 42,523|
|Bỏ tên, gốc và lật|67,037 / 71,966 / 8,689 / 88,582|70,520 / 67,268 / 5,893 / 44,004|
|Bỏ tên, bốn bản|68,234 / 73,640 / 7,180 / 71,624|73,037 / 69,695 / 5,609 / 40,266|

Khi không có tên trong từ điển, phép bỏ là đồng nhất. Chỉ xét 13.105 / 11.064 sketch có ánh xạ, lợi bốn bản đổi từ +2,34 [1,17, 3,76] / +3,36 [1,50, 5,42] xuống +2,07 [0,71, 3,58] / +3,01 [1,00, 5,18]. Theo thứ tự Ext-1 / Ext-2, lấy trung bình hai thứ tự thêm phép tô và phép lật để phân bổ tương tác, mọi hiệu tính bằng điểm mAP trên toàn tập.

| Yếu tố | Đủ tên [95%] | Bỏ tên [95%] |
|---|---|---|
|Tô|+1,33 [0,29, 2,66] / +2,71 [1,10, 4,49]|+1,27 [0,10, 2,67] / +2,54 [0,84, 4,40]|
|Lật|+0,84 [0,69, 1,00] / +0,87 [0,60, 1,13]|+0,67 [0,46, 0,88] / +0,74 [0,47, 1,00]|

Ba ví dụ đã khiến đặt giả thuyết đều giữ được phần lớn mức tăng. Trên ray lợi bốn bản là +15,57 trước và +15,32 sau. Bat là +12,44 và +11,63. Mouse là +12,38 và +12,69. Các con số theo lớp này được xem sau khi biết thứ hạng. Có thể cả các từ gần nghĩa hoặc từ khác cũng nói về chủ thể. Không kết luận chỉ từ bề mặt của ba tên.

## Kiểm tra số nghĩa danh từ

Dùng số synset của danh từ theo [tài liệu WordNet](https://wordnet.princeton.edu/documentation/wndb5wn) trên 23 / 18 lớp đủ điều kiện. Lấy Spearman giữa đặc tính của lớp và chênh AP bình quân của lớp, đủ tên trong phép chấm. Mỗi lớp một phiếu. Khi bỏ cả ba ví dụ khỏi hai tập tương ứng còn 22 / 16 lớp.

| Mối liên hệ | Ext-1 / Ext-2, ρ [95%] |
|---|---|
|Số nghĩa và mức tăng|−0,15 [−0,56, 0,35] / +0,06 [−0,47, 0,55]|
|AP gốc và mức tăng|−0,09 [−0,55, 0,36] / −0,64 [−0,83, −0,27]|
|Số nghĩa, kiểm soát hạng AP gốc|−0,17 [−0,60, 0,31] / −0,20 [−0,73, 0,41]|
|Số nghĩa, loại ví dụ|−0,28 [−0,64, 0,21] / −0,24 [−0,70, 0,27]|
|Số nghĩa, loại ví dụ và kiểm soát hạng AP gốc|−0,27 [−0,67, 0,23] / −0,39 [−0,87, 0,20]|

Không có quan hệ dương rõ ở cả hai tập. Số nghĩa từ điển cũng không đo trực tiếp khả năng CLIP nhầm vật thể trong ảnh. Số lớp nhỏ và cả hai tập đã được dùng phát triển nhiều lần.

## Kiểm chứng

A100 qua training-free.ipynb. Từ cùng thư mục đầu ra như shared_light_grade.py chạy `python -u ../patchstudy/name_removal.py`. Sau khi lấy hai JSON về patchstudy, chạy `python -B patchstudy/name_senses.py` để tải chỉ mục WordNet tạm trong RAM và kiểm tra SHA. Không dùng chỉ mục này ở chấm ảnh. Thử pixel với singleton, đảo, lặp, thay các sketch, thêm và bỏ photo khác kể cả các ảnh mạnh cho cả năm hàng trực tiếp. Lệch điểm tối đa dưới 1,19×10⁻⁶. Dựng điểm bỏ tên độc lập bằng triệt tiêu một tọa độ hoặc trừ tích, chênh dưới 10⁻¹². Chấm lại cả chín hàng bằng KD-SBIR, 9 worker, lệch AP và P dưới 0,000024 điểm. Lần đầu dừng trước chấm vì tổng hợp sai số cặp đơn đã giảm một chiều, sửa tại 8fb72136, chạy lại cả hai. Không bỏ ảnh trùng. Dùng cùng hoán vị và bootstrap ghép lớp 10.000 lượt, seed 42. Không mở TU-Berlin.
