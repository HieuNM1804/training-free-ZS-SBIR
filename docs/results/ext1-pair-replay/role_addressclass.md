# Ghép đúng ảnh nguồn hơn nhưng xếp hạng theo lớp kém đi

19/12/2026 · Ext‑1 phát triển · Kaggle T4 · `research/shared-competition-readout` trên `4922e206`. [Kế hoạch sau quan sát seed 42 ở phép ghép](role_addressclass-plan.md) · [Mã T4](../../../experiments/ext1_pair_replay/role_addressclass.py) · [Lần hai](../../../experiments/ext1_pair_replay/role_addressclass43.py) · [Phân tích CPU](../../../experiments/ext1_pair_replay/role_addressclass_report.py) · [Bảng](role_addressclass.txt) · [NPZ 42](role_addressclass.npz) · [NPZ 43](role_addressclass43.npz).

**Phép kiểm tra bác bỏ việc dùng nhận diện ảnh nguồn làm đại diện cho truy hồi theo lớp.** Cùng một thay đổi có thể cải thiện tín hiệu trong lớp và làm xấu xếp hạng giữa các lớp. Đây là đối chứng hậu nghiệm cho phép đọc R, chưa phải kết quả chuyển tập.

## Giữ nguyên từng head, thay cách ghép giữa head

Tại 49 patch đầu vào block cuối, mỗi head có một hoán vị cố định trong từng nhóm vị trí đối xứng. Một seed xác định một bảng cho cả hai miền, dùng cùng bảng với mọi ảnh, hoán vị đồng thời attention và value. Đầu ra trung bình của từng head không đổi. [Phép gộp R](radial.md) tính moment của tổng đóng góp từ nhiều head ở mỗi chỉ số nên vector có thể đổi. Không đổi pixel, không chấm nhiều biến thể rồi tổng hợp hoặc chọn seed. Mỗi cột của mỗi điều kiện được tính độc lập.

Chấm đủ 14.179 sketch và 17.100 photo bao gồm bản trùng. Mỗi lần chấm chỉ dùng một truy vấn. Hai cột cuối đo riêng trên 2.500 nguồn có sketch. Thắng nguồn là xác suất xếp ảnh nguồn cao hơn một ảnh nguồn khác cùng lớp. Ghép cặp đo khả năng chọn đúng cách ghép hai sketch với hai photo cùng lớp sau suy luận, lấy từ [kiểm tra ghép](role_addresspair.md).

| Điều kiện | mAP@all | P@100 | mAP@200 | P@200 | Thắng nguồn (%) | Ghép cặp (%) |
|---|---:|---:|---:|---:|---:|---:|
| R gốc |72,526|78,078|78,559|77,528|62,376|71,825|
| Hoán vị 42 |71,698|77,646|78,141|77,002|63,176|73,563|
| Hoán vị 43 |71,586|77,575|78,060|76,928|63,169|73,538|

| Chênh so R | mAP@all [CI95] | mAP@200 [CI95] | Thắng nguồn [CI95] | Ghép cặp [CI95] |
|---|---:|---:|---:|---:|
| Seed 42 |−0,828 [−1,276, −0,408]|−0,418 [−0,671, −0,166]|+0,800 [0,422, 1,218]|+1,738 [1,132, 2,384]|
| Seed 43 |−0,939 [−1,386, −0,532]|−0,499 [−0,755, −0,251]|+0,794 [0,377, 1,234]|+1,713 [1,094, 2,375]|

Khoảng bootstrap ghép theo 25 lớp truy vấn, 5.000 lần seed 42, gallery cố định. Với mỗi hoán vị, mAP@all giảm ở 21 lớp. Có 15 và 14 lớp vừa giảm AP vừa tăng thắng nguồn. Trong đó 12 lớp gặp cả hai hiện tượng ở cả hai seed. Sai số lớn nhất giữa evaluator gốc trên truy vấn kiểm tra của từng lô với bản vector hóa là 2,39 × 10⁻⁷. Chênh thắng nguồn so phép tính trên tích vô hướng thô dưới 0,000034 điểm phần trăm.

## Phán quyết

- Giữ giả thuyết hẹp rằng trong R, cách liên kết các head theo đúng chỉ số patch góp phần cải thiện phân biệt lớp so với hai cách ghép cố định này. [Hai cách ghép theo attention](role_reindex.md) cũng giảm mAP@all.
- Bác bỏ việc gán mọi lợi ích của địa chỉ thật cho khả năng ghép đúng ảnh nguồn. Hai phép hoán vị cho phát hiện ngược chiều ở chỉ số này. Hệ quả thực hành là mọi cơ chế mới phải dự đoán tác động lên nhiều cặp đúng–sai khác lớp. Tín hiệu trong lớp chỉ có vai trò chẩn đoán.
- Không kết luận có đánh đổi tất yếu cho các cách đọc khác hoặc mọi hoán vị. Cùng thay đổi chỉ số cũng tác động tới độ dài và hướng của tổng đóng góp ở từng patch. Cần đối chứng riêng trước khi quy lợi ích cho hình dạng, nền hoặc các bộ phận đối tượng. Chưa có bằng chứng bộ dữ liệu khác gặp hiệu ứng này.
