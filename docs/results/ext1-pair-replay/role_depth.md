# Mức tăng có giữ được ở hai độ sâu xếp hạng?

18/12/2026 · `research/within-source-tradeoff` trên `4922e206` · Kaggle Tesla T4. Chỉ Ext‑1 phát triển. 14.179 truy vấn, 17.100 photo, 25 lớp. Giữ cả bản trùng. Đóng băng OpenAI CLIP ViT‑B/32, đầu vào RGB, không thay đặc trưng, prompt, tham số hay gallery. Đọc lại đặc trưng lưu từ lần chạy trước. mAP@all vẫn là tiêu chí chính thức. Dùng thêm mAP@200 của chính evaluator gốc trên cùng ma trận điểm để kiểm tra ảnh hưởng của độ sâu. Mẫu số AP@200 là số kết quả đúng trong top 200, chặn dưới ở một. Không diễn giải phép trừ hai metric là đóng góp chính xác của các hạng sau 200.

| So sánh trên Ext‑1 | Δ all [CI95] | Lớp tăng | Δ @200 [CI95] | Lớp tăng |
|---|---:|---:|---:|---:|
| z so B1 |+9,21 [5,61, 13,25]|22|+6,78 [3,45, 10,55]|20|
| z so B1 × W₀ |+3,35 [0,62, 6,88]|13|+3,43 [1,02, 6,50]|18|
| z so U |+2,82 [0,62, 4,95]|18|+0,10 [−1,50, 1,61]|15|
| z so h |+3,42 [1,70, 5,30]|18|+1,61 [−0,45, 3,83]|12|
| C so G |+2,49 [1,48, 3,50]|21|+1,59 [0,87, 2,39]|19|
| R so G |+2,98 [1,75, 4,23]|21|+1,99 [1,13, 2,94]|21|
| R so C |+0,48 [0,13, 0,85]|19|+0,41 [0,16, 0,66]|19|

Khoảng 95% theo bootstrap ghép cặp 25 lớp, 5.000 lần, seed 42. Đây là chẩn đoán sau khi phát triển. Chưa hiệu chỉnh cho nhiều phép thử hoặc quá trình chọn phương pháp. Mức lệch lớn nhất so với hàm chuẩn trên truy vấn cuối của mỗi lô là 2,39 × 10⁻⁷ theo thang 0–1.

## Phần nào có thể chuyển sang một giao thức khác?

Giữ z nguyên trạng. So với B1 × W₀, mức tăng thay đổi +0,087 [−1,293, 1,349] điểm khi đổi độ sâu. So với B1, mức tăng giảm 2,427 [1,029, 3,784]. Hai đối chứng trả lời hai câu hỏi khác nhau. Phép đo trên cùng tập này không ước lượng hiệu ứng độ sâu trên tập khác.

[U và h](refine_measure.md) là hai đối chứng gần z. U cấp cùng trọng số cho từng mục trong bộ từ của z. h chuẩn hóa tổng tọa độ của từng vector z bằng một, giữ nguyên hướng. So với U, thay đổi mức tăng ở @200 so với all là −2,723 [−4,266, −1,232] điểm. So với h là −1,807 [−2,832, −0,663]. Ở @200 chưa tách được hiệu ứng của z khỏi hai đối chứng với độ tin cậy này. Không thể gán mức tăng trên các bộ khác cho cơ chế này nếu thiếu đối chứng cùng tài nguyên trên đó.

Với mỗi đóng góp patch mᵢ đã nhân attention, [G](mass_swap.md) cộng mᵢmᵢᵀ, C chia mỗi số hạng cho attention trung bình của patch, [R](radial.md) chia cho độ dài mᵢ. C và R cùng bảo toàn tổng khi chia nhỏ đóng góp và trọng số theo cùng tỷ lệ. G đạt 69,549, khác fixed-prefix zero-data 69,159. C đã đem lại 2,492 trong 2,977 điểm cải thiện của R so với G. C và R đều có lợi ở hai độ sâu, song riêng thay C bằng R chưa cho bước tăng lớn. Đây là bằng chứng trong Ext‑1, chưa đo chuyển bộ cho C hoặc R trong lượt này.

## Tái lập

Trên cache Ext‑1, chạy các mô-đun GPU bằng `python -m experiments.ext1_pair_replay.role_metricshift` và `python -m experiments.ext1_pair_replay.role_visualdepth`. Chạy tên tương ứng có thêm `_report` trên CPU sau khi lưu hai tệp npz về thư mục này.

- Văn bản [kế hoạch](role_metricshift-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_metricshift.py) · [CPU](../../../experiments/ext1_pair_replay/role_metricshift_report.py) · [dữ liệu](role_metricshift.npz) · [bảng](role_metricshift.txt)
- Thị giác [kế hoạch](role_visualdepth-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_visualdepth.py) · [CPU](../../../experiments/ext1_pair_replay/role_visualdepth_report.py) · [dữ liệu](role_visualdepth.npz) · [bảng](role_visualdepth.txt)

## Cùng một lớp có tăng ở cả hai độ sâu?

Phân tích bổ sung sau khi có bảng tổng. Lấy hai cột mAP trong `sums` của mỗi tệp dữ liệu, trừ đối chứng trong từng lớp rồi đếm số hiệu dương trên cùng một hàng. Hai độ sâu dùng cùng gallery và tương quan với nhau.

| So sánh | Tăng cả hai | Tăng đúng một | Không tăng ở cả hai |
|---|---:|---:|---:|
| z so B1 |20|2|3|
| z so B1 × W₀ |13|5|7|
| z so U |12|9|4|
| z so h |12|6|7|
| C so G |18|4|3|
| R so G |19|4|2|
| R so C |18|2|5|

[Kiểm tra trên CPU](../../../experiments/ext1_pair_replay/role_transport_report.py) · [Bảng](role_transport.txt). Với k lớp có trọng số bằng nhau và gallery cố định, mức tăng thấp nhất có thể ở từng độ sâu là trung bình k hiệu nhỏ nhất. Tập lớp cho cận dưới có thể khác nhau giữa hai độ sâu. Mã kiểm tra cận bằng vét cạn trên 30 bảng nhỏ và kiểm tra lại số lớp tăng đồng thời.

| So sánh | Thấp nhất trong mọi nhóm 20 lớp, all | Thấp nhất trong mọi nhóm 20 lớp, @200 |
|---|---:|---:|
| z so B1 |+4,976|+2,873|
| z so B1 × W₀ |+0,134|+0,604|
| z so U |+0,905|−1,246|
| z so h |+1,667|−0,648|
| C so G |+1,473|+0,772|
| R so G |+1,777|+1,001|
| R so C |+0,186|+0,162|

## Quyết định nghiên cứu

Giữ z làm mốc hiệu năng. Dừng hướng sửa các cặp lỗi riêng lẻ. Ưu tiên giả thuyết có thể kiểm tra trên mọi ảnh và có đối chứng cùng thông tin. Một ví dụ là CLIP đã phân bổ trọng số cho patch trước khi tính moment. Bình phương trực tiếp đóng góp của patch có thể làm sai tỷ lệ bằng chứng khi vật thể chiếm số patch khác nhau. C và R có chung tính bất biến đại số, nhưng còn khác G về mức tập trung. Chưa thể kết luận bất biến là nguyên nhân. [Đối chứng khớp độ tập trung](mass_flat.md) đã giữ sketch ở C và thay riêng phía photo. Khi ép tổng bình phương trọng số về cùng mức với C, mAP tăng từ 70,030 lên 71,382. C đạt 72,041. Phần còn lại 0,659 điểm vẫn có thể liên quan đến hình dạng phân bố trọng số. Chưa tách riêng được tác động của bất biến. Bản thân phép đổi bậc đã có [tiền lệ](radial.md). Hiện chưa coi R hoặc z là đóng góp chính đã được kiểm chứng.

Giữ các ngưỡng mAP và bootstrap đã thống nhất. Báo cáo cả độ phủ, mAP@200 phụ và đối chứng gần nhất trên Ext‑1. Chỉ dùng các kết quả chuyển bộ đã khóa để báo cáo. Không điều chỉnh phương pháp bằng hai tập đó. Không tạo thêm tập độc lập từ các lớp hoặc độ sâu của chính Ext‑1.

## Độ nhạy đồng thời với tỷ trọng lớp và độ sâu

18/12/2026 · `research/photo-inclusion-probability` tại `4922e206` · CPU, chỉ dùng hai tệp kết quả Ext‑1 của [phép đo văn bản](role_metricshift.npz) và [thị giác](role_visualdepth.npz). [Mã](../../../experiments/ext1_pair_replay/role_jointdepth_report.py) · [Bảng](role_jointdepth.txt). Chạy `python -m experiments.ext1_pair_replay.role_jointdepth_report`.

Phân tích hậu nghiệm mở rộng [đối chứng tỷ trọng lớp](role_robust.md). Với từng nhóm trong 53.130 nhóm năm lớp, tính trung bình đều theo lớp của chênh lệch trên cùng các truy vấn ở hai độ sâu. Tất cả ảnh trong gallery và thứ hạng đều giữ nguyên. Các nhóm chồng lấn. Tỷ lệ nhóm không ước lượng xác suất thành công trên bộ dữ liệu mới.

| So sánh | Lớp tăng ở cả hai | Nhóm tăng ở cả hai | Ngưỡng tham khảo | Nhóm đạt ngưỡng ở cả hai |
|---|---:|---:|---:|---:|
| z so B1 |20/25|97,86%|4|74,68%|
| z so B1 × W₀ |13/25|87,05%|1,5|55,64%|
| z so U cùng từ vựng |12/25|51,69%|1,5|18,15%|
| R so G |19/25|98,95%|2|44,76%|
| R so C |18/25|89,52%|2|0%|

Mức tăng của z so với B1 xuất hiện trên nhiều lớp hơn mức tăng do thay quy tắc trên cùng bộ từ. Nếu mỗi lớp chiếm tối đa 2/25 tổng trọng số, cận thấp nhất của z so với tích lần lượt là −0,804 và −0,247 ở all và @200. Hai cận tối ưu riêng từng độ sâu. R so với G giữ cận dương ở cả hai độ sâu nhưng phần hơn C còn nhỏ. G khác fixed-prefix. Chưa chọn phương pháp mới từ phép đo này. Giữ nguyên tiêu chí chính thức. Khi sàng lọc, báo kèm đối chứng gần nhất cùng tài nguyên và mức tăng qua các lớp ở hai độ sâu.
