# Đảo thứ hạng khi đổi chéo cách đọc 601 tên

22/12/2026 · `research/redraw-error-identity` · `4922e206` · Sketchy Ext‑1 phát triển · [Thiết kế](role_idxor-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_bidxor.py) · [Đối chiếu](../../../experiments/ext1_pair_replay/role_idxor_report.py) · [Bảng số](role_idxor.txt) · [Đổi mốc](role_idanchor.md)

**Bác dự báo phần đảo chéo nghiêm ngặt giải thích quá nửa tương tác.** Cố định dãy giá trị sketch và thứ tự tên photo, đổi hai yếu tố còn lại trong bốn tổ hợp, lặp lại ở cả bốn trạng thái cố định. Với cùng một sketch, kiểm tra cùng cặp photo đúng và sai. Một lượt đảo chéo có lợi khi hai tổ hợp cùng hệ đều xếp ảnh đúng lên trước, còn cả hai tổ hợp khác hệ đều xếp ngược. Đảo chéo có hại là trường hợp ngược lại. Chỉ xếp vào nhóm nghiêm ngặt nếu không có điểm hòa. Tổng cộng 637.181.399.316 lượt so cặp, có lặp qua bốn trạng thái. Tất cả photo trùng được giữ nguyên.

| Đóng góp vào tương tác | Lượt | Điểm mAP [CI95] |
|---|---:|---:|
| Có lợi nghiêm ngặt |274.074.754|+0,374 [0,243, 0,538]|
| Có hại nghiêm ngặt |181.583.410|−0,233 [−0,319, −0,161]|
| Ròng nghiêm ngặt |455.658.164|+0,142 [0,017, 0,280]|
| Các mẫu khác ngoài đảo chéo và hòa đảo chéo | |+1,787 [0,901, 2,801]|
| Toàn bộ tương tác | |+1,929 [0,943, 3,057]|

Tỷ số ròng là 7,35% của tương tác. Phần đảo chéo có hòa đóng góp ròng khoảng 0,000019 điểm. Ròng nghiêm ngặt trừ toàn bộ phần còn lại bằng −1,645 [−2,545, −0,858]. Bootstrap ghép theo 25 lớp, 5.000 lượt. AP ở 16 trạng thái khớp từng truy vấn trong 2,22 × 10⁻⁷. Hai GPU chia việc theo thứ tự tên photo trong cùng thí nghiệm 601 tên. Không dùng z vào phép đọc này.

Phần ròng này chỉ định lượng mẫu đảo chéo đã định nghĩa. Phần còn lại có thể bao gồm thay đổi một phía, tương tác biên điểm chưa làm đảo cả bốn dấu, đổi thứ tự giữa ảnh đúng và tính phi tuyến của precision. Không suy ra phần còn lại là cộng tính hay phần mAP có thể lấy lại. Kết quả chưa đủ để phát triển phương pháp chọn ghép theo từng truy vấn.
