# Thay một tên bằng hai tên riêng biệt

18/12/2026 · Ext‑1 phát triển · research/distinct-latent-events trên e04f01ef · T4. [Chẩn đoán trước](event_pair.md) · [Thiết kế và công thức](distinct_pair-plan.md) · [MVP](../../../experiments/ext1_pair_replay/distinct_pair.py) · [Dữ liệu](distinct_pair.npz) · [CPU](../../../experiments/ext1_pair_replay/distinct_pair_report.py) · [Bảng 25 lớp](distinct_pair.txt)

**Loại dù đạt 77,122 mAP và 79,531 P@100.** Chênh với bản một tên 78,014 âm qua CI. Với tích B1 × W0 có chênh điểm dương nhưng không ổn định qua bootstrap lớp. Không thay kích thước tập hay hệ số.

Cho p là xác suất của từng tên, μ là prior đã khóa. Hai quan sát độc lập dùng cùng nhãn ẩn được thay bằng cùng một tập hai ID khác nhau, xác suất tỷ lệ với tích xác suất hai tên. Trọng số tọa độ tập là xác suất tập chia căn prior tập. Dùng [k-DPP đường chéo](https://icml.cc/2011/papers/611_icmlpaper.pdf), [positive-pair kernel](https://arxiv.org/pdf/2210.01883#page=19) và [CLIP](https://proceedings.mlr.press/v139/radford21a.html). Mỗi ảnh được mã hóa riêng. Chi phí tính mỗi cặp tuyến tính theo 33.121 nhờ đồng nhất thức đa thức đối xứng bậc hai. Không dùng ảnh seen, nhãn, thống kê gallery hoặc chọn từ theo benchmark để tạo descriptor.

| Chỉ số | Một tên | Hai tên | Chênh và CI95 |
|---|---:|---:|---:|
| mAP lớp |78,014|77,122|−0,892 [−1,626, −0,197]|
| P@100 |80,176|79,531|−0,645 [−1,566, 0,225]|
| Thắng một trong 99 nguồn cùng lớp |54,923|56,155|+1,232 [0,617, 1,940]|
| [Ghép hai cặp theo log](code_inverse.md) |61,918|63,544|+1,626 [0,854, 2,359]|
| Top 1 nguồn trong lớp |1,471|1,883|+0,412 [0,157, 0,687]|

So với B1 gốc +8,319 [4,982, 12,135], so với tích cũ +2,454 [−0,309, 6,100]. Cùng cách chấm, mAP và P@100 trọng số từng truy vấn trên đủ 17.100 photo. Các chỉ số nguồn chỉ chẩn đoán trên 2.500 nguồn cùng trọng số, 100 ảnh mỗi lớp. Bootstrap ghép 25 lớp, 5.000 lần seed 42, phụ thuộc gallery và quyết định trên tập phát triển.

Trong số thực, nếu cho phép hai vị trí dùng cùng một ID thì sau phép căn chung, đối chứng trở về đúng điểm một tên. Sai số kiểm tra trực tiếp tọa độ cặp trên ví dụ nhỏ dưới 4 × 10⁻¹⁹. AP với thứ tự double trước căn là 77,122159, evaluator cho 77,122120. Trường hợp hòa cực đoan đưa mAP vào [77,110, 77,134].

Ở snail, mAP giảm 4,36 trong khi chỉ số nguồn tăng 5,42 điểm. Ở windmill, mAP giảm 2,74 còn chỉ số nguồn tăng 5,88. Tín hiệu có thể hỗ trợ nhận ảnh nguồn nhưng gây hại cho những photo cùng lớp không có chi tiết giống sketch. Để khẳng định cơ chế này cần phân tích AP trên các vị trí thật sự thay đổi. Chỉ riêng kết quả trung bình không xác định được nguyên nhân.

[Phân rã AP theo vị trí từng photo](event_cross.md) cho thấy nhóm ảnh đúng có ít bằng chứng đa dạng hơn hai đối chứng sai cùng mức điểm chiếm 26,00% và đóng góp −1,233 điểm.
