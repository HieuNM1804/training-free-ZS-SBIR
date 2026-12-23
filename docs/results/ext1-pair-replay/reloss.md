# Lặp lại lỗi giữa bản vẽ và mức giảm chi phí theo lớp

[Kế hoạch](reloss-plan.md) · [Mã GPU](../../../experiments/ext1_pair_replay/reloss.py) · [Dữ liệu](reloss.npz) · [Tái lập](../../../experiments/ext1_pair_replay/reloss_report.py) · [Kết quả](reloss.txt)

Sketchy Ext‑1 phát triển, T4, `research/sketch-principal-transport` trên `e04f01ef40504c31c564b8cfdf6853175ac83488`. Mỗi cặp đảo hạng thuộc cùng nhóm ở cả hai đầu so sánh nếu cố định bản vẽ đối chứng. Phân rã lấy kỳ vọng trên bản vẽ khác cùng nguồn. Lấy mẫu độc lập 2.048 cặp theo chi phí mỗi truy vấn mỗi đầu đọc mỗi lần, seed 142 và 143. AP từng truy vấn khớp ba bản lưu sai lệch dưới 1,91 × 10⁻⁷. Chi phí bốn nhóm cũ theo fixed-prefix sai lệch dưới 0,004 điểm so với [tính chính xác](summary.txt). Khoảng 95% bootstrap 5.000 lần theo 25 lớp trên trung bình hai lần, không hiệu chỉnh đa kiểm định.

| Biểu diễn | mAP | Ảnh nguồn đúng, bản vẽ khác đúng cả ba | Ảnh nguồn đúng, bản vẽ khác sai cả ba | Ảnh nguồn đúng, ba cách đọc bất đồng |
|---|---:|---:|---:|---:|
| Fixed-prefix a |69,159|18,063|6,367|3,563|
| Tổng căn có dấu g |70,196|17,441|6,200|3,449|
| Moment sketch A |71,183|17,365|5,633|3,204|
| Giảm mất AP từ g sang A |+0,988 [−0,222, 2,180]|+0,076 [−0,869, 0,962]|+0,567 [0,340, 0,809]|+0,245 [0,066, 0,443]|

Ba cột cuối là chi phí tính bằng điểm AP, chưa bao gồm các trường hợp ảnh nguồn sai hay thiếu bản vẽ lại. **Bác bỏ dự đoán cải thiện chủ yếu trên lỗi riêng từng bản vẽ.** Nhóm dự đoán giảm ít hơn tổng các nhóm khác 0,836 điểm [0,132, 1,644]. Khi thay riêng bản vẽ đối chứng bằng a, g hoặc A, hiệu ở nhóm bản vẽ đối chứng đúng lần lượt −0,039, +0,008 và +0,515, cả ba khoảng đều chứa 0. Chưa thể kết luận moment thắng g ổn định về mAP.

## Những lỗi nào thay đổi?

Từ g sang A, chi phí của cặp cũ được sửa là 8,004 điểm [6,472, 9,682]. Chi phí cặp mới bị đảo là 7,207 [5,462, 9,267]. Chi phí các cặp vẫn sai giảm 0,191 [−0,910, 1,304] vì hạng của ảnh đúng đổi. Có 89,37% phần sửa và 87,54% phần phát sinh cách nhau trên 0,001 ở đầu có lỗi. Từ a sang A, ba số hạng tương ứng là +10,466 −7,751 −0,690, cho +2,024 [0,558, 3,514] khi tính trước làm tròn. Việc đối chiếu chỉ dùng các mốc đã có.

**Bổ sung sau khi xem dữ liệu.** Nhóm ảnh nguồn đúng và bản vẽ đối chứng sai ở cả ba cách đọc giảm 0,564 và 0,571 điểm ở hai seed. Giảm ở 23/25 lớp, bỏ từng lớp còn từ 0,503 đến 0,623. So với chi phí ban đầu của nhóm, giảm 9,15% [5,32%, 13,07%]. Dùng riêng từng cách đọc a, g và A cho bản vẽ đối chứng cho mức giảm 0,927, 0,880 và 0,373 điểm, cùng dương ở cận dưới. Tuy vậy, hiệu giảm tuyệt đối giữa hai nhóm đồng thuận chỉ +0,492 [−0,285, 1,371]. Không thể khẳng định cải thiện tuyệt đối ở nhóm này lớn hơn nhóm kia. Bản vẽ đối chứng là một mẫu ngẫu nhiên cùng nguồn, không đại diện cho mọi bản vẽ lại. Chưa xác định nguyên nhân vật lý của sự lặp lại.
