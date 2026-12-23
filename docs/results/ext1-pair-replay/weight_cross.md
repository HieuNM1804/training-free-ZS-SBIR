# Phép chiếu chạm đến bao nhiêu tổn thất AP?

[Đối chiếu R, B1 và W0 trên mọi cặp vẽ cùng nguồn](paired_overlap.md)

Sketchy Ext‑1 phát triển, `research/weight-moment-null` trên `e04f01ef`, Kaggle Tesla T4. [Kế hoạch](weight_cross-plan.md) · [Lượt đầu](../../../experiments/ext1_pair_replay/weight_cross.py) · [Chạy lại](../../../experiments/ext1_pair_replay/weight_cross_replay.py) · [CPU](../../../experiments/ext1_pair_replay/weight_cross_report.py) · [Dữ liệu](weight_cross_replay.npz) · [Kết quả](weight_cross.txt)

Phép chiếu M có đóng góp dương 0,305 và âm 0,226 điểm, ròng +0,080 [−0,076, 0,220] so R. Nửa ảnh âm có đáp ứng M cao trong lớp chiếm 16,317 trên 27,474 điểm mất tại R. Đổi sang M giúp +0,221 trên nhóm này và làm mất 0,142 ở nhóm còn lại. Phân rã theo thứ tự của số ảnh đúng, không cần cố định danh tính ảnh đúng ở cùng bậc. Bootstrap 25 lớp truy vấn ghép, 5.000 lượt seed 42, gallery cố định.

## Giới hạn của hai bảng xếp hạng đã chốt

Cho từng ảnh sai quyền đứng sau số ảnh đúng lớn hơn trong hai bảng. Các lựa chọn cùng thực hiện được bằng cách xếp mỗi ảnh sai vào khoảng giữa hai bậc thứ tự ảnh đúng tương ứng. Đây là lựa chọn thuận lợi nhất vì đưa thêm một ảnh sai lên trước không làm tăng precision tại bất cứ ảnh đúng nào. Trần có nhãn đạt 72,834, tăng 0,309 [0,228, 0,400]. Kết quả chỉ giới hạn các lựa chọn vị trí đó giữa R và M. Không phải phương pháp suy luận hoặc trần cho mọi phép biến đổi. Kiểm tra vét cạn 576 cặp hoán vị hai ảnh đúng và hai ảnh sai.

Lượt đầu dùng lô 128 khi chiếu photo, có 138 giá trị AP của M lệch quá 4 × 10⁻⁷ so với MVP. Chạy lại theo đúng lô 64 và cách trích xuất MVP cho evaluator khớp chính xác 28.358 giá trị AP, sai số tối đa của tính tay so evaluator là 2,01 × 10⁻⁷. Lưu cả hai tệp, dùng lượt tái lập để kết luận. Không xác lập lô là nguyên nhân duy nhất.
