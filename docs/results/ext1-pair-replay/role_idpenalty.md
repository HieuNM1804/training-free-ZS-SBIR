# Đổi cách đọc có làm giảm số cặp xếp sai?

22/12/2026 · `research/redraw-error-identity` · `4922e206` · [Thiết kế](role_idpenalty-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_bidpenalty.py) · [Phân tích](../../../experiments/ext1_pair_replay/role_idpenalty_report.py) · [Bảng bootstrap](role_idpenalty.txt) · [Đối chiếu từng cặp](role_idxor.md)

Trên Sketchy Ext‑1, xét cùng một ảnh đúng ở bốn trạng thái của thứ tự tên sketch và dãy giá trị photo. Mỗi ảnh sai đứng trước nó làm mất 1/(P r) với P là tổng số ảnh đúng và r là hạng hiện tại. Chọn một mức phạt chung cho bốn trạng thái. Phần do số đảo dùng mức phạt chung này. Phần còn lại là hiệu chỉnh khi mức phạt đổi theo hạng. Từng tổng khớp tương tác AP cho từng truy vấn. Kiểm tra cả 16 trạng thái trên hai T4, chia theo thứ tự tên photo. AUC tính theo thứ hạng của evaluator kể cả khi điểm hòa.

Các số hạng có thể bù nhau và phụ thuộc cách chọn mức phạt chung. Không dùng từng số hạng để dự báo mức tăng mAP có thể đạt. Đây là phân tích phụ thuộc nhãn sau khi xếp hạng. Không điều chỉnh đầu ra CLIP, chọn từ hay trộn từ điển. Cả 17.100 ảnh vẫn được giữ.

## Kết quả

Tương tác giữa thứ tự tên sketch và dãy giá trị photo bằng +1,929 [0,943, 3,057] điểm mAP. Với mỗi cặp đúng–sai có trọng số bằng nhau trong từng truy vấn, tương tác AUC vẫn dương +0,489 [0,064, 0,964] điểm, 18/25 lớp tăng. Hai thống kê này là sai phân bậc hai trong bảng 16 trạng thái. Không cộng chúng vào mức cải thiện khi chuyển từ B1 sang W₀.

| Mức phạt chung cho mỗi ảnh đúng | Phần số cặp đảo | Phần đổi mức phạt | Hiệu [CI95] |
|---|---:|---:|---:|
| Trung bình cộng |+11,542|−9,613|21,155 [3,602, 38,321]|
| Trung bình nhân |+6,688|−4,759|11,447 [2,421, 21,028]|
| Nghịch đảo hạng trung bình chia P |+4,879|−2,951|7,830 [2,010, 14,347]|

Dấu nhất quán qua ba quy ước, độ lớn thay đổi mạnh. Hai phần đối dấu vì hạng của ảnh đúng cũng thay đổi khi số ảnh sai đứng trước nó thay đổi. Không xem chúng là hai nguyên nhân độc lập. Sai số lớn nhất so với bảng 16 trạng thái là 2,22 × 10⁻⁷ AP. Tái lập AP của lượt đảo chéo trong 10⁻¹⁰ cho mọi truy vấn. CI95 bootstrap ghép 25 lớp, 5.000 lượt, seed 42. [Chẩn đoán trên từng bản vẽ](role_idread.md) · [Cận thay một thành phần](role_idcost.md) · [Phân rã attention](role_idpath.md).
