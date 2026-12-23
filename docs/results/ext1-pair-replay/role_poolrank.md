# Phân biệt lớp và nhận ra đúng ảnh nguồn trên Ext‑1

18/12/2026 · research/photo-inclusion-probability · 4922e206 · Kaggle Tesla T4 · OpenAI CLIP ViT‑B/32. Giữ toàn bộ 14.179 sketch, 17.100 photo và mọi bản trùng. Các nhóm chỉ dùng sau khi đã xếp hạng. CI95 ghép 25 lớp, 5.000 lần, seed 42, chưa hiệu chỉnh cho nhiều phép thử. Tập phát triển duy nhất.

| Cách đọc | mAP chính thức | Thắng mọi ảnh khác cùng lớp | Thắng 99 nguồn khác cùng lớp | Thắng ảnh cùng lớp không có bản vẽ |
|---|---:|---:|---:|---:|
| CLS |30,161|57,351|55,614|57,544|
| z với thứ tự từ sketch trước MLP |75,025|61,105|54,391|62,200|
| z |78,014|61,457|54,926|62,513|

Ba cột cuối là tỷ lệ phần trăm ảnh gốc đứng trên một ảnh đối chứng, tính đều theo 2.500 nguồn. Mỗi bản vẽ có trọng số bằng nhau trong nguồn. Giữ thứ tự gốc của evaluator khi hòa. Nguồn là ảnh có sketch được vẽ từ đó. Mỗi lớp có 100 nguồn. ZS‑SBIR coi toàn bộ photo cùng lớp là đúng. Không dùng nhận diện nguồn thay mAP.

So với CLS, lợi thế của z giảm từ +4,106 [0,413, 7,859] xuống −0,688 [−1,891, 0,783] khi chỉ so với nguồn khác. Ảnh nguồn khác cũng thắng ảnh không có bản vẽ thường xuyên hơn CLS tới 5,626 điểm. Có bằng chứng về ưu tiên nhóm ảnh được dùng để vẽ, chưa đủ bằng chứng về cải thiện nhận diện đúng nguồn. Đổi thứ tự từ sketch của z tăng 2,989 [1,074, 5,067] mAP chính thức. Hiệu ứng trên tỷ lệ thắng 99 nguồn khác là 0,536 [−0,050, 1,293].

Lần đếm đầu tính cả ảnh gốc ở hai cột. Lần sau so trực tiếp hạng và loại tự so sánh. Kiểm tra mọi truy vấn sau khi trừ một phiếu ở lần đầu, sai số dưới 10⁻⁷. AP không bị ảnh hưởng. [Kế hoạch](role_poolrank-plan.md) · [GPU gốc](../../../experiments/ext1_pair_replay/role_poolrank.py) · [GPU đếm lại](../../../experiments/ext1_pair_replay/role_poolrank_strict.py) · [CPU](../../../experiments/ext1_pair_replay/role_poolrank_report.py) · [Bảng](role_poolrank.txt).

## Đối chứng với cùng thứ tự xếp hạng

| Biểu diễn | mAP chính thức | Thắng 99 nguồn khác (%) | Thắng ảnh không có bản vẽ (%) |
|---|---:|---:|---:|
| B1 |68,803|58,354|64,637|
| B1 × W₀ |74,668|56,951|63,035|
| Fixed-prefix không ảnh seen |69,159|60,717|63,701|
| R |72,526|62,376|64,440|
| z |78,014|54,926|62,513|

So với R, z tăng 5,488 [1,368, 9,810] mAP nhưng giảm 7,449 [−8,565, −6,358] điểm phần trăm khi so đúng ảnh với 99 nguồn khác ở cả 25 lớp. So với B1 × W₀, hai hiệu lần lượt là +3,346 [0,616, 6,883] và −2,025 [−3,027, −0,975]. So với B1 là +9,211 [5,612, 13,245] và −3,428 [−4,592, −2,344]. R so với fixed-prefix cải thiện cả hai phép đo, +3,367 [2,334, 4,369] và +1,659 [1,252, 2,057]. Không có căn cứ để coi sự đánh đổi của z là bắt buộc.

Với mỗi truy vấn, tách các số hạng precision trong AP thành 100 ảnh nguồn và phần còn lại, giữ nguyên thứ hạng. Lấy trung bình đều theo nguồn, z hơn B1 × W₀ tương ứng +3,625 và +3,437 điểm. Hiệu giữa hai mức tăng +0,188 [−0,678, 1,270]. Chưa thấy lợi ích chỉ tập trung vào ảnh được chọn làm nguồn. Chênh lệch tuyệt đối trung bình giữa AP tính lại và AP đã lưu tối đa 1,08 × 10⁻⁶, lớn nhất từng truy vấn 0,000192 với B1 × W₀. Toàn bộ bảy cột của z trùng lần đếm trực tiếp trước.

## Một chênh lệch biến mất sau khi cân bằng đối chứng

Phép dò dùng từ đứng đầu ở một miền, bỏ cả nhóm chứa từ này khỏi phân bố từ của từng ứng viên miền còn lại và tính độ tương đồng với vector văn bản kỳ vọng. Từ bị che vẫn được biết khi chấm phép dò. Tỷ lệ thắng đo khả năng dự đoán từ qua miền, không phải mAP. Khi hai hướng dùng các quần thể đối thủ khác nhau, photo có vẻ tốt hơn sketch **6,669** [3,516, 9,656] điểm phần trăm trong cùng lớp. Sau khi cân bằng cả mục tiêu và đối thủ theo 2.500 nguồn, chênh lệch còn **−0,455** [−0,947, 0,048]. Phân bổ thay đổi bằng cách lấy trung bình hai thứ tự cân bằng cho thấy 6,943 [4,107, 9,673] điểm đến từ quần thể đối thủ và 0,181 [−0,057, 0,435] từ trọng số mục tiêu.

Trong phép dò đã cân bằng, sketch và photo thắng 86,468% và 81,289% khi so khác lớp, 50,640% và 50,185% khi so trong lớp. Mức tham chiếu ngẫu nhiên là 50%. Không dùng bất đối xứng ban đầu để thiết kế bộ sửa riêng phía photo. Phép dò này không xác định nguyên nhân chênh lệch giữa các bộ dữ liệu.

## Tái lập

Từ dữ liệu của [lần tái lập z](refine_replay.md), chạy các mô-đun theo thứ tự dưới đây bằng `python -m experiments.ext1_pair_replay.<tên>`. Tệp kết quả GPU cần đặt trong thư mục báo cáo trước bước CPU.

- `role_substitute` · [Kế hoạch](role_substitute-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_substitute.py) · [Dữ liệu](role_substitute.npz) · [CPU](../../../experiments/ext1_pair_replay/role_substitute_report.py) · [Bảng](role_substitute.txt)

- `role_balancedwords` · [Kế hoạch](role_balancedwords-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_balancedwords.py) · [Dữ liệu](role_balancedwords.npz) · [CPU](../../../experiments/ext1_pair_replay/role_balancedwords_report.py) · [Bảng](role_balancedwords.txt)

- `role_poolcontrols` · [Kế hoạch](role_poolcontrols-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_poolcontrols.py) · [Dữ liệu](role_poolcontrols.npz) · [CPU](../../../experiments/ext1_pair_replay/role_poolcontrols_report.py) · [Bảng](role_poolcontrols.txt)
