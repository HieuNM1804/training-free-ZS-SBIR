# Việc hai miền dùng chung một hoán vị cải thiện riêng chỉ số ảnh nguồn

19/12/2026 · Sketchy Ext‑1 phát triển · `research/shared-competition-readout` trên `4922e206` · Kaggle T4. [Thiết kế](role_crossindex-plan.md) · [Mã GPU](../../../experiments/ext1_pair_replay/role_crossindex.py) · [Đổi chiều](../../../experiments/ext1_pair_replay/role_crossindex43.py) · [Phân tích CPU](../../../experiments/ext1_pair_replay/role_crossindex_report.py) · [Bảng](role_crossindex.txt) · [AB](role_crossindex.npz) · [BA](role_crossindex43.npz).

A và B là hai hoán vị theo head, trong từng nhóm vị trí đối xứng của lưới 7 × 7, giữ từng cặp attention và value. Chữ đầu chỉ sketch, chữ sau chỉ photo. O giữ nguyên vị trí. Mỗi phép đo dùng một biểu diễn mỗi ảnh và toàn bộ 17.100 photo, gồm mọi bản trùng. [Thí nghiệm trước](role_addressclass.md) chỉ có AA và BB so với OO. Trước khi dùng chéo, không tách được ảnh hưởng của thay đổi trong một ảnh và việc hai bên dùng chung quy ước.

| Chỉ số | OO | AA | BB | AB | BA |
|---|---:|---:|---:|---:|---:|
| mAP@all |72,526|71,698|71,586|71,661|71,612|
| mAP@200 |78,559|78,141|78,060|78,130|78,055|
| Thắng nguồn (%) |62,376|63,176|63,169|62,370|62,522|

| Hiệu trên thống kê đã chấm | mAP@all [CI95] | mAP@200 [CI95] | Thắng nguồn [CI95] |
|---|---:|---:|---:|
| Dùng chung trừ dùng chéo |+0,005 [−0,009, 0,019]|+0,008 [−0,013, 0,026]|+0,727 [0,553, 0,926]|
| Dùng chéo trừ gốc |−0,889 [−1,341, −0,477]|−0,467 [−0,729, −0,207]|+0,071 [−0,221, 0,390]|
| Dùng chung trừ gốc |−0,884 [−1,332, −0,474]|−0,459 [−0,712, −0,210]|+0,797 [0,408, 1,219]|

Dùng chung là trung bình hai thống kê AA và BB, dùng chéo là AB và BA. Không gộp điểm trước xếp hạng. Tỷ lệ thắng nguồn dùng từng truy vấn độc lập, cân theo nguồn, so với 99 nguồn còn lại cùng lớp. Dùng chung tăng tỷ lệ này ở **25/25 lớp** so với dùng chéo. Khoảng ghép theo 25 lớp truy vấn, 5.000 lần seed 42, gallery cố định. Các đầu đọc dùng cùng tệp đặc trưng gốc. Sai số evaluator trên các truy vấn kiểm tra dưới 2,4 × 10⁻⁷.

Phát hiện hẹp nằm ở việc tách được hai ảnh hưởng. Liên hệ do quy ước chung có ích cho ảnh nguồn trong cặp thử nghiệm này. Thiệt hại mAP theo lớp vẫn xuất hiện dù có hay không có quy ước chung. Kết quả phù hợp với việc cấu trúc bên trong từng ảnh quan trọng cho khả năng phân biệt lớp. Chưa xác định thành phần là nền, bố cục hay nội dung vật thể. Chưa có kiểm chứng ở các cặp hoán vị khác. Không sử dụng phép đổi chéo để thiết kế hệ chấm điểm.
