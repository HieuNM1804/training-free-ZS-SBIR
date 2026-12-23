# Kiểm tra kết luận bằng chuẩn Euclid

[Kế hoạch](euclid-plan.md) · [GPU](../../../experiments/ext1_pair_replay/euclid.py) · [CPU](../../../experiments/ext1_pair_replay/euclid_report.py) · [Dữ liệu](euclid.npz) · [Thống kê](euclid.txt) · [Thước đo gallery](magnitude.md)

Ext‑1 phát triển, 14.179 sketch, 17.100 photo, 25 lớp. Tái lập vector ở hai đầu sai số 1,20 × 10⁻⁷. Không hòa ở biên top 10 trong lớp. F và N lần lượt là fixed-prefix và CLS gốc. Photo giữ F. Tâm S lấy từ nhiều sketch cân bằng lớp, loại nguồn. Chỉ chẩn đoán.

Tỷ số ‖S‖/‖q−S‖ trung bình giảm từ 2,046 xuống 0,519. Giữ cả hai hướng của N, chỉ đổi tỷ lệ thành F, mAP từ 49,230 lên 68,226. Giữ tỷ lệ N và thay riêng hướng S thành F, mAP còn 31,893. Sau khi chia đều trên 6 thứ tự thay, đóng góp vào chênh 19,929 là +23,452 [19,460, 27,537] do tỷ lệ, −9,409 [−12,862, −5,962] do hướng S và +5,885 [4,643, 7,227] do hướng phần dư. Cả bốn phép đổi tỷ lệ có ΔmAP dương trên 25/25 lớp. Kết luận quá nửa giữ cho mAP khi dùng cả hai thước đo. Với đúng nguồn top 10 trong lớp, chỉ chuẩn Euclid vượt kiểm định.

Trong chênh log tỷ lệ điểm, +1,3656 do độ dài và −0,2903 do thay đổi khuếch đại của gallery cộng thành +1,0753. Tách hướng và độ dài theo metric khác nhau chuyển tới 9,482 điểm giữa các thành phần. Không thể gán tỷ phần duy nhất cho hướng. Cần giữ chênh giữa các sketch khi giảm phần chung. Chỉ giảm độ dài toàn vector không thể thay đổi thứ hạng cosine.
