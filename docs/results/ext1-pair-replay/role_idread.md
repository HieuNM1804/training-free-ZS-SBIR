# Đổi cách đọc có lợi cho bao nhiêu truy vấn?

22/12/2026 · `research/redraw-error-identity` · `4922e206` · [Đăng ký](role_idread-plan.md) · [Mã](../../../experiments/ext1_pair_replay/role_idread_report.py) · [Số liệu](role_idread.txt) · [16 tổ hợp](role_b1spectrum.md)

Trên 14.179 sketch của Ext‑1, 10.296 tăng AP và 3.883 giảm AP khi chuyển từ B1 sang W₀. Tính trên đủ truy vấn, phần tăng đóng góp +7,710 mAP, phần giảm −1,926, tổng +5,785. Trung vị chênh lệch +1,285 điểm AP. 2.896 tăng ít nhất 10 điểm và 852 giảm ít nhất 10 điểm. 20/25 lớp tăng trung bình. Tất cả ảnh trùng vẫn được chấm.

Sau khi loại hiệu trung bình lớp, độ lặp lại của AP giữa các lần vẽ một ảnh nguồn ở B1 là 0,270, ở W₀ là 0,253 và ở z là 0,276. Với chênh W₀ trừ B1 chỉ còn 0,103 [0,075, 0,131]. Hệ số dùng tích chéo hai lần vẽ cùng nguồn trừ tích chéo hai nguồn cùng lớp, chia cho bình phương một lần vẽ trừ cùng đối chứng. Mỗi nguồn có ít nhất hai sketch được tính như nhau, 2.499 nguồn. Không dùng AP để chọn phương pháp cho từng sketch.

**Bác dự báo chính.** Độ lặp lại của tác dụng thay dãy giá trị photo là 0,104 và thay thứ tự tên sketch là 0,081. Chênh 0,023 [−0,032, 0,070]. Không có căn cứ coi tác dụng của thay đổi phía photo ổn định theo vật thể hơn thay đổi phía sketch. Khoảng tin cậy theo 25 cụm lớp, 5.000 lượt ghép.
