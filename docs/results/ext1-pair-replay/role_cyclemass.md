# Kiểm tra riêng tử số và mẫu số của phép đổi trọng số tên

Sketchy Ext‑1 phát triển, 14.179 truy vấn và 17.100 ảnh. Từng lượt dùng một từ điển. [Thiết kế](role_cyclemass-plan.md) · [Thử nghiệm gốc](role_cycleword.md) · [Bảng kiểm chứng](role_cyclemass.txt) · [Mã báo cáo](../../../experiments/ext1_pair_replay/role_cyclemass_report.py).

Gọi p và q là phân bố tên của sketch và photo, r là trọng số nhất quán giữa hai mẫu câu. A = p·q. M = ((p ⊙ r)·(q ⊙ r))/(p·r). H = A/(q·r). C = M/(q·r). M và H chỉ là đối chứng chẩn đoán. Hệ số 1/(p·r) cố định khi xếp hạng cùng truy vấn.

| Từ điển | A | M | H | C | C trừ A và khoảng bootstrap 95% theo 25 lớp |
|---|---:|---:|---:|---:|---:|
| 601 | 74,587 | 74,475 | 74,609 | 74,515 | −0,072 [−0,203, 0,029] |
| 32.875 | 75,101 | 72,401 | 74,729 | 74,901 | −0,200 [−1,938, 1,409] |

Trên Z, thêm chuẩn hóa phía photo sau khi đổi trọng số khôi phục 2,500 điểm [1,384, 3,666] đã mất ở M. Dùng riêng chuẩn hóa lại giảm 0,372 điểm. Tương tác C − M − H + A đạt 2,871 điểm [2,377, 3,364]. Loại cơ chế này vì không cải thiện mAP so với A. Chưa có bằng chứng hiệu quả trên bộ đánh giá độc lập.

Lần chấm FP64 riêng có sai khác AP tuyệt đối trung bình tới 7,79 × 10⁻⁶. Bảng dùng bộ đánh giá gốc chạy lại cả bốn điều kiện. A và C khớp từng truy vấn, cả bốn chỉ số ở cả hai từ điển với lượt gốc.
