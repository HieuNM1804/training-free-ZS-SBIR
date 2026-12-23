# Ảnh sai giải thích phần lớn mức tăng ổn định khi thay hệ số từng photo

18/12/2026 · Sketchy Ext‑1 phát triển · research/lexical-refinement-invariance trên e04f01ef · T4. [Kế hoạch](refine_side-plan.md) · [GPU](../../../experiments/ext1_pair_replay/refine_side.py) · [Dữ liệu](refine_side.npz) · [CPU](../../../experiments/ext1_pair_replay/refine_side_report.py) · [Kết quả từng lớp](refine_side.txt)

Ở [đối chứng cùng hướng](refine_audit.md), chuẩn hóa L1 làm mAP giảm 3,420 điểm. Trong đó, biến thiên độ dài vector giữa các photo cùng lớp D đóng góp +1,682 điểm cho hệ gốc. Dùng nhãn sau khi mã hóa để giải thích D. Với mỗi sketch, cho phép D tác động riêng lên photo cùng lớp (P) và photo khác lớp (N). Tính chênh AP sau từng phép thay, lấy trung bình cả hai thứ tự P trước hoặc N trước, rồi lấy trung bình hai trường hợp có và không có chênh lệch trung bình lớp M. Nhờ đó P + N bằng D theo từng truy vấn. Tái lập cả bốn trạng thái gốc của phân rã trước với sai số 0. Phép phân rã dùng nhãn và không tham gia suy luận.

| Nhóm theo W0 | D | Phía đúng P | Phía sai N | P − N, CI95 |
|---|---:|---:|---:|---:|
| 25 lớp |+1,682|+0,372|+1,311|−0,939 [−1,284, −0,597]|
| 17 lớp có từ phổ biến trùng |+1,909|+0,529|+1,380|−0,850 [−1,202, −0,501]|
| 8 lớp lệch từ |+1,194|+0,032|+1,162|−1,130 [−1,949, −0,348]|

**Phía ảnh sai chiếm 77,9% của D.** N dương ở 25/25 lớp, CI95 toàn tập [1,033, 1,598]. P dương ở 19/25 lớp, CI95 [0,177, 0,566]. Ví dụ windmill có P = −0,118 và N = +2,896. Với bell, P = −0,751 và N = +1,594. Ở cả hai, AP có thể tăng ngay khi phần thay đổi trực tiếp trên các photo đúng làm giảm AP. Các con số chỉ áp dụng cho thành phần D trong so sánh với chuẩn L1. Không áp dụng tỷ lệ 77,9% cho chênh với B1 × W0.

Khi xếp hạng theo vector chuẩn L1, chia các ảnh đúng mỗi truy vấn thành hai nửa theo số ảnh sai đứng trước. Chia đều các trường hợp hòa tại biên. Phần log hệ số của nửa khó cao hơn 0,297 [0,225, 0,369], dương ở 22/25 lớp. Như vậy, có dấu hiệu ưu tiên lại ảnh đúng đang đứng thấp. Hiệu ứng N vẫn lớn hơn rõ rệt. Đây là so sánh có điều kiện trên cùng bảng xếp hạng, chưa xác định nền, texture hay hình dáng gây ra khác biệt. Bootstrap ghép theo 25 lớp, giữ gallery, 5.000 mẫu seed 42.

Kết quả gợi ý cần phân biệt hai đích khi đánh giá phương pháp. Một hệ số photo cố định cho mọi sketch có thể hạn chế ảnh sai đứng quá cao trên nhiều truy vấn. Phân biệt chi tiết giữa hai ảnh cùng lớp đòi hỏi bằng chứng riêng về quan hệ giữa nét vẽ và nội dung từng ảnh. Thước đo ảnh nguồn so với W0 hiện chưa xác nhận lợi ích thứ hai.
