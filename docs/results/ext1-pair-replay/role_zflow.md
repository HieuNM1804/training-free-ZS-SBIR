# Phân rã thiệt hại theo từng ảnh sai của mô hình tập

22/12/2026 · `research/sketch-set-containment` trên `4922e206` · [Đăng ký](role_zflow-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_zflow.py) · [Dữ liệu](role_zflow.npz) · [Đối chiếu CPU](../../../experiments/ext1_pair_replay/role_zflow_report.py) · [Bảng](role_zflow.txt)

Chỉ Sketchy Ext‑1. Theo dõi từng ID ảnh sai khi đổi từ z sang tập khả năng. Tính đóng góp biến thiên AP theo số ảnh đúng mà ID này vượt thêm hoặc mất đi, với trọng số thay đổi theo cả hai thứ hạng của ảnh đúng thứ j. Kiểm tra trên mọi hoán vị âm và cách đặt ba ảnh đúng trong sáu hạng. Sai số lớn nhất khi cộng về chênh AP thật là 3,29 × 10⁻¹⁴. Bảng [phía ảnh đúng](role_zcover.md) dùng cách chia khác cho cùng tổng.

| Đại lượng | MVP tập | Đối chứng khớp độ tập trung |
|---|---:|---:|
| Điểm được khi ảnh sai lùi |+1,855|+1,423|
| Điểm mất khi ảnh sai lên |−8,325|−3,747|
| Thiệt hại từ ảnh nằm sau hạng 200 ban đầu |98,99%|97,82%|
| Thiệt hại từ ảnh đó đi vào 200 hạng đầu |12,79%|5,20%|
| Thiệt hại từ ảnh từng đứng sau mọi ảnh đúng |3,71%|2,55%|
| Tỷ trọng điểm mới do các từ có p sketch ≤ prior, cân theo thiệt hại |17,74%|19,77%|

**Phần lớn ảnh gây thiệt đã nhận được bằng chứng dương từ sketch.** Từ có p photo cao nhất có p sketch vượt prior ở 84,25% thiệt hại của MVP, trong khi tỷ lệ này ở toàn bộ ảnh sai cân đều trong truy vấn chỉ 9,86%. Tỷ trọng sau hạng 200 tự nó ít phân biệt vì 99,76% ảnh sai vốn đã ở đó. Ngược lại, 59,48% ảnh sai chưa từng vượt ảnh đúng nào nhưng chỉ gây 3,71% thiệt hại. Bài toán là giữ phân biệt giữa các ứng viên có bằng chứng dương khác mức. Không suy ra chỉ cần xóa từ yếu hay hạ trọng số một ảnh. Kết quả này giải thích thất bại của MVP, không phải nguyên nhân của mọi lỗi ở z gốc.

Chỉ chấm một lần với gallery cố định giữ đủ bản sao. CI ghép 25 lớp truy vấn, 5.000 lần seed 42 trong bảng chi tiết.
