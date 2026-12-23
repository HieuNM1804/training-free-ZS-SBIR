# Đọc CLS trước và sau MLP trên cùng các cặp ảnh

23/12/2026 · Ext‑1 phát triển · `research/paired-reader-crossings` trên `4922e206` · hai T4, 14.179 sketch × 17.100 ảnh, giữ trùng, CI95 ghép 25 lớp, 5.000 lượt seed 42.

[Đọc qua các tầng](role_twopath.txt) lấy hai lượt 256 cặp theo phần mất AP trên mỗi sketch và đầu đọc. Sai khác với [đếm toàn bộ](role_gaprun.md) dưới 0,02 điểm cho bốn nhóm. Khi trả photo về đầu block 12, Z sửa 45,92% phần lỗi mới nhưng đánh mất 39,93% phần đã sửa. Cân theo chi phí AP ban đầu ở hai hệ, chênh là −2,82 [−5,69, −0,32] trên các cặp đổi trạng thái. Chỉ số này không đo trực tiếp thay đổi mAP. Điểm hòa khi thăm dò từng tầng tính nửa, nên khác nhẹ thứ tự evaluator ở đầu mút. Loại giả thuyết bỏ block 12.

[Đếm chính xác ba đầu đọc](role_tripcost.txt) với chi phí sai là 1/(số ảnh đúng × hạng ảnh đúng). Riêng các cặp chỉ Z sai chiếm 7,26 trong 24,90 điểm mất AP, trong đó 3,12 từng đúng khi đọc Z trước MLP cuối. Tương tự W₀ sai riêng 7,88 điểm. Không thể dùng các con số này làm mức tăng kỳ vọng khi sửa một tầng.

[Phân rã theo nhóm](role_crossmlp.txt) · [Tỷ lệ](role_crossrate.txt) · [Đổi thời điểm đối chứng](role_timeanchor.txt) · [Thiết kế](role_timeanchor-plan.md). Với Z, trên những cặp mà cả B1 và W₀ đều đúng sau MLP, mức mất AP đầu vào là 9,53 và MLP sửa 59,95% phần này. Cặp cả hai đều sai mất 9,22 và sửa 17,37%. Sau tính cả lỗi mới và thay đổi hạng, hai nhóm đóng góp +2,28 và +0,08. Các cặp còn lại đóng góp +0,58 trong mức tăng 2,94 của Z gốc.

Nếu cả hai đầu đọc đối chứng đều giữ nguyên quyết định trước và sau MLP, hai nhóm đóng góp +1,56 và +0,24. Chênh tỷ lệ giảm mất AP 17,26 điểm phần trăm [0,02, 31,95]. Nếu chỉ dùng quyết định trước MLP, chênh còn 8,60 [−8,31, 23,22]. Đây là phân tích thăm dò trên những cặp có độ khó khác nhau. Cận dưới rất gần 0 nên chưa thể khẳng định ổn định. Với B1, cố định quyết định của W₀ và Z cho chênh ngược dấu −15,70 [−24,97, −7,19]. Không dùng các nhóm này khi suy luận. [Thí nghiệm tiếp theo](role_innov-plan.md).
