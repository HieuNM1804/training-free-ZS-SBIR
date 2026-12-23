# Đặt cùng tên đầu và cùng ảnh nguồn trước khi đánh giá tên thứ hai

23/12/2026 · `research/source-excluded-kernel` trên `4922e206` · CPU từ kết quả của hai T4, Sketchy Ext‑1 phát triển. 14.179 sketch, 17.100 photo giữ trùng. [Kế hoạch bỏ tên đầu](role_outside-plan.md) · [Mã](../../../experiments/ext1_pair_replay/role_outside_report.py) · [Kết quả](role_outside.txt) · [Kế hoạch đổi hai tên](role_secondname-plan.md) · [Mã](../../../experiments/ext1_pair_replay/role_secondname_report.py) · [Kết quả](role_secondname.txt).

Nhóm vắng có hai tên đầu sketch đều vắng trong hai tên đầu của mọi photo đúng. Phân nhóm sau chấm, không có sẵn khi suy luận. F là AP gốc, H chỉ tên đầu, R bỏ riêng tên đầu và chuẩn hóa. H và R giữ cùng cách chấm photo. Sai lệch tái lập AP trước can thiệp tối đa 0,00051 điểm ở 17 sketch Z. B1 khớp tuyệt đối. Dùng F gốc.

| Hệ | Nhóm | n | F | H | R |
|---|---|---:|---:|---:|---:|
| B1 | Vắng |1.731|14,97|5,55|16,91|
| B1 | Còn lại |12.448|76,29|65,75|67,46|
| Z | Vắng |3.988|41,40|11,79|42,19|
| Z | Còn lại |10.191|88,29|76,35|82,74|

Giữ cùng lớp và cùng tên đầu, chênh F−R của nhóm vắng trừ nhóm còn lại thành +3,11 [1,98, 4,50] ở B1 và +0,07 [−0,18, 0,30] ở Z. Không thể quy riêng khác biệt gộp cho tác hại của tên đầu. Chỉ các ô có cả hai nhóm mới đóng góp. Cân theo số nhỏ hơn trong mỗi ô.

## Đổi chỗ xác suất của hai tên dẫn đầu

Giữ xác suất của mọi tên khác, giữ mọi photo. Khi tên thứ nhất vắng, so mức thay đổi AP giữa nhóm có tên thứ hai xuất hiện và nhóm vắng cả hai. Giữ cùng nguồn và tên thứ nhất, chênh +4,11 [2,01, 6,54] trên B1 và +1,08 [0,65, 1,51] trên Z. Mẫu ghép nhỏ, tương đương 131 và 126 cặp trên 22 lớp. Chênh AP trước can thiệp +14,83 và +17,73 cho thấy độ khó vẫn khác. Không nhận diện được một hiệu ứng nhân quả của sự xuất hiện tên thứ hai. Bootstrap lớp 5.000 lần seed 42.

Cho phép biết nhãn để chọn giữ hoặc đổi cho mỗi sketch vẫn chỉ tăng tối đa 1,116 điểm B1 và 0,210 điểm Z. Giữ quyết định loại [phép đổi thứ tự](role_signmap.md). R chứa cả tên thứ hai. Cần can thiệp riêng phần sau hai tên để xác định quy mô đóng góp.
