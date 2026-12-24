# P117 · Cắt đường cộng attention phía photo có chuyển giao?

**P01 đạt M = 68.273.** Chênh +0.698 so với Qproj, +1.777 so với FP. Trên Ext‑1, P01 kém đối chứng tráo vị trí 0,026 điểm. Chưa chứng minh vị trí patch giải thích mức tăng. Đo chuyển giao thăm dò theo yêu cầu, không coi là chọn phương pháp cuối. P116b được định trước riêng trên Ext‑1.

## mAP [CI95]

|Cấu hình|Ext‑1 @all|Ext‑2 @200|TU @all|S|M|
|---|---:|---:|---:|---:|---:|
|CLIP|30.161 [23.737 · 36.757]|36.176 [27.845 · 44.792]|29.087 [23.011 · 35.664]|33.169|31.808|
|FP|69.159 [63.843 · 74.402]|64.692 [57.355 · 71.687]|65.640 [58.977 · 71.885]|66.925|66.497|
|Qproj|70.186 [64.873 · 75.324]|65.504 [57.934 · 72.623]|67.037 [60.444 · 73.111]|67.845|67.576|
|P01|70.326 [64.957 · 75.523]|66.157 [59.100 · 73.030]|68.338 [61.736 · 74.363]|68.241|68.273|
|Psham|70.353 [65.030 · 75.544]|66.234 [59.511 · 72.732]|68.737 [62.141 · 74.695]|68.294|68.441|

S là trung bình hai cột Sketchy. M là trung bình ba cột. Hai split Sketchy có lớp chung, không coi độc lập.

## Precision [CI95]

|Cấu hình|Ext‑1 @100|Ext‑2 @200|TU @100|
|---|---:|---:|---:|
|CLIP|41.414 [31.925 · 51.103]|33.657 [26.273 · 41.436]|46.362 [38.210 · 54.811]|
|FP|76.854 [71.721 · 81.619]|61.531 [54.165 · 68.748]|74.381 [68.118 · 80.273]|
|Qproj|77.768 [72.846 · 82.378]|62.460 [54.898 · 69.835]|75.244 [69.099 · 80.961]|
|P01|78.137 [73.303 · 82.622]|63.189 [56.140 · 70.112]|75.854 [69.624 · 81.489]|
|Psham|77.925 [73.140 · 82.404]|63.224 [56.460 · 69.838]|75.912 [69.717 · 81.525]|

## P01 trừ từng đối chứng

|Tập|Mốc|ΔmAP [CI95]|Lớp ↑/↓|Truy vấn ↑/↓|Bỏ một lớp|Cặp sửa / hỏng|Đúng vào / ra 200|
|---|---|---:|---:|---:|---:|---:|---:|
|Ext‑1|CLIP|40.165 [35.430 · 45.106]|25/0|13677/502|[39.145 · 41.257]|26940873529 / 3155394983|1458335 / 456569|
|Ext‑1|FP|1.167 [0.557 · 1.792]|19/6|8812/5366|[1.013 · 1.278]|1534534859 / 1204372960|298730 / 261513|
|Ext‑1|Qproj|0.141 [-0.357 · 0.604]|14/11|7599/6580|[0.074 · 0.267]|1412015699 / 1396545239|291389 / 281936|
|Ext‑1|Psham|-0.026 [-0.573 · 0.482]|14/11|6850/7329|[-0.135 · 0.119]|736110399 / 920954665|222299 / 216094|
|Ext‑2|CLIP|29.980 [22.611 · 36.896]|18/3|10946/1567|[28.906 · 31.852]|16502939937 / 2548448446|1092004 / 342246|
|Ext‑2|FP|1.465 [0.284 · 2.613]|15/6|6836/3946|[1.087 · 1.780]|1302880277 / 840391005|241066 / 198977|
|Ext‑2|Qproj|0.652 [-0.795 · 1.959]|13/8|5896/4691|[0.416 · 0.972]|1288940436 / 850573939|233487 / 214983|
|Ext‑2|Psham|-0.078 [-1.066 · 0.753]|15/6|5857/4553|[-0.216 · 0.225]|572754876 / 575104565|151238 / 152112|
|TU‑Berlin|CLIP|39.250 [33.892 · 44.631]|30/0|2087/43|[38.243 · 40.281]|8968112010 / 763069866|207694 / 73655|
|TU‑Berlin|FP|2.698 [1.829 · 3.615]|27/3|1764/366|[2.447 · 2.844]|569592228 / 315310322|47566 / 40877|
|TU‑Berlin|Qproj|1.301 [0.319 · 2.265]|21/9|1446/684|[1.085 · 1.487]|457202402 / 458316909|48575 / 45870|
|TU‑Berlin|Psham|-0.399 [-0.657 · -0.170]|5/25|732/1398|[-0.438 · -0.332]|181914631 / 220170378|28104 / 28646|

Cặp ảnh đúng và sai được đếm trên toàn bảng theo thứ tự KD. Thành viên top 200 được tính riêng. Chênh lệch AP ghép từng truy vấn, lấy lại mẫu 10.000 lần theo lớp, seed 42, khoảng phân vị. Các cột mAP dùng thang 100.

## Thời gian và tài nguyên

|Tập|Toàn lượt (s)|Mở worker và lập chỉ mục (s)|Đỉnh lúc lập chỉ mục (MiB)|p50 / p95 mỗi truy vấn (ms)|
|---|---:|---:|---:|---:|
|Ext‑2|1156.95|48.71|938.9|14.78 / 16.68|
|TU‑Berlin|373.01|101.70|1432.8|16.97 / 20.93|

Độ trễ đo cho cả năm cách đọc, gồm gửi và nhận qua pipe. Chưa đo P01 độc lập.

## Cấu hình và giới hạn

RGB → ViT-B/32 đóng băng → một vector chuẩn hóa mỗi ảnh → cosine → bộ chấm KD. FP lấy query cố định từ CLS đầu vào, attention trên 49 patch của block 12. P01 dùng FP cho sketch. Với photo, gọi x là token vào block 11, a là cập nhật attention và m là MLP kèm LN. Thay x+a+m(x+a) bằng x+m(x+a), rồi đọc FP. Qproj bỏ phần song song với CLS ở sketch. Psham tráo vị trí cập nhật a trước khi đi vào m, chỉ để kiểm chứng. Tất cả chung backbone và tiền xử lý. Không dùng nhãn khi suy luận. Không bỏ ảnh trùng.

Khóa đầu (tệp cục bộ) và log lỗi (tệp cục bộ) lưu hai lượt dừng ở truy vấn đầu, không có bảng AP. Khóa sửa (tệp cục bộ) đổi đúng phép nhận hai giá trị trả về trong evaluator và checksum. Không đổi checkpoint, cách đọc, bộ chấm KD hay tiêu chí. Mỗi tập có một lượt thành công. Log (tệp cục bộ) · Kiểm tra Ext‑2 (tệp cục bộ) · Kiểm tra TU (tệp cục bộ) · [Kết quả](repair/result.json) · [Độ nhạy](sensitivity.json). Ext‑1 lấy từ [P115](../P115/README.md). Tất cả điểm đều đo trực tiếp. Không tuyên bố SOTA.

Từng lớp và số truy vấn có tại [Ext‑1](sketchy_1_class.csv), [Ext‑2](sketchy_2_class.csv), [TU](tuberlin_class.csv). Truy vấn đơn được kiểm tra bằng cách chạy lại A sau B, đồng thời từ chối hai sketch trong một lần. Kiểm tra bổ sung dùng đúng gói P117 đã khóa. Với hai sketch kiểm tra mỗi tập, chạy A–B–A và B–A trên hai tiến trình riêng. Với A còn đảo thứ tự toàn gallery rồi lập chỉ mục riêng một nửa để so ID chung. Cả năm cấu hình có sai số cosine tối đa bằng 0. Khi đảo gallery, P01 đổi 82 vị trí đồng điểm trên Ext‑2 và 520 trên TU, đều ngoài top 200. Thành viên và thứ tự top 200 của P01 giữ nguyên. Kiểm tra thứ tự tuyệt đối toàn bảng chưa đạt. Giữ chấm KD gốc và mọi ảnh trùng. Tập con chỉ dùng thử tính độc lập, không dùng chấm điểm. Mã khóa (tệp cục bộ) · Ext‑2 (tệp cục bộ) · TU (tệp cục bộ) · Nhật ký (tệp cục bộ). Không dùng TU để thiết kế, điều chỉnh hay chọn biến thể.

## Lịch sử đánh giá

Đây là lần đo P01 theo yêu cầu người dùng. P01 là ứng viên không tráo patch có điểm cao nhất trên Ext‑1 ở P115, còn Psham là đối chứng âm có điểm cao hơn. Cả hai chưa vượt tiêu chí của đề tài. TU đã được xem trong những nghiên cứu trước. Lịch sử Git có các lượt `df6b04dc`, `205890ed`, `6d4b30bb`, `c8b2ce13`, `f37574da`, `5c801514` và `b7eaaf9a`. Các bản khóa không tự chứng minh đã chấm. Chưa xác nhận lịch sử đó bao gồm mọi lượt thủ công. Không coi đây là lần xác nhận độc lập đầu tiên.

## Tái lập

Nhánh `research/visual-locked-transfer`, mã trong `experiments/visual_locked_transfer`. Thư mục `repair` lưu gói thực thi (tệp cục bộ) và checksum (tệp cục bộ). Mã trước sửa ở `b24e16d4`, sau sửa ở `6c867dd4`. Dùng `score_fixed.py`, `extra.py`, `report117.py` theo thứ tự tại workspace gốc để kiểm tra lại bản lưu. Nếu tái lập trên Kaggle, dùng phiên offline sạch và chính gói đã khóa, thư mục làm việc riêng mỗi tập. Đặt biến P117_SPLIT theo tên split, CUDA_VISIBLE_DEVICES một T4, OMP_NUM_THREADS, MKL_NUM_THREADS và OPENBLAS_NUM_THREADS đều bằng 1. Chạy `python -Bu verify.py 5beec2b1817b168615312d55455c33e0ef7cdf5edefbc60969ed1a991f09250a`. Không ghi đè bằng chứng cũ.

