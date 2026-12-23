# Cặp không chung tên đóng góp bao nhiêu vào AP?

23/12/2026 · Ext‑1 phát triển · `research/source-excluded-kernel` trên `4922e206`. [Thiết kế](role_disjoint-plan.md) · [Mã](../../../experiments/ext1_pair_replay/role_disjoint_report.py) · [Số liệu](role_disjoint.txt). Dùng AP gốc từng truy vấn và nhãn để phân tích 14.179 sketch cùng 17.100 photo, giữ bản trùng. Không áp dụng chặn theo tên khi suy luận.

Gọi m là tỷ lệ ảnh đúng có chung ít nhất một trong k tên đứng đầu với sketch. Precision tại từng hạng không quá 1 nên phần AP của nhóm không chung tên ít nhất bằng max(0, AP−m). Phần mất của nhóm này ít nhất bằng max(0, 1−AP−m). Tính riêng từng truy vấn rồi cộng lại và chia cho tổng AP hoặc tổng mất tương ứng. Kiểm tra mọi thứ hạng ba trạng thái độ dài 8 có ít nhất một ảnh đúng.

| Hệ | k | Tỷ lệ AP tối thiểu [CI95] | Truy vấn m=0 | Tỷ lệ tổng mất do nhóm truy vấn m=0 |
|---|---:|---:|---:|---:|
| B1 |1|55,64 [45,28, 66,06]|27,59|60,32|
| B1 |2|26,94 [20,31, 34,99]|12,21|33,27|
| W₀ |1|53,80 [45,94, 61,87]|25,34|57,98|
| Z |1|83,46 [77,14, 89,07]|43,49|79,60|
| Z |2|70,18 [63,48, 76,70]|28,13|66,19|

Đơn vị %. Bootstrap ghép 25 lớp, 5.000 lượt, seed 42. Cận dưới mất của Z khi k=2 đạt 87,23% nhưng kỳ vọng khi hoán vị vị trí ảnh đúng trong truy vấn là 94,57%. Cận dưới chênh lệch âm, chưa biết có phần mất vượt tần suất hay không. Tập m=0 có thể khó vì nguyên nhân khác. Chưa chứng minh rằng ép tên trùng sẽ giúp. Xem [đối chứng ghép tên](role_codeperm.md).
