# P119 · Tách tác động cặp patch trong MLP 11

**Loại Padd.** So với FP trên Ext‑1, bỏ phần tương tác của từng cặp ở photo chỉ tăng 0,241 điểm [−0,251, +0,744]. Lợi ích không ổn định qua lớp. Biên trên bộ ba sẵn sai tăng nhưng số ảnh đúng vào top 200 nhiều hơn số ra chỉ 2.109 trên 14.179 sketch. Chưa giải thích được lỗi mới. Sẽ kiểm tra vì sao trong cùng nhóm bộ ba tổn thất AP được lấy lại và tạo mới gần triệt tiêu nhau.

Đặt Fij = m(x_i + a_j), với m là LN2 rồi MLP gốc. Thay Fii bằng trung bình hàng i cộng trung bình cột i trừ trung bình chung. Giữ nguyên đường cộng trực tiếp a_i. Đầu ra một vector FP cho mỗi ảnh, giữ nguyên cosine. Chỉ nhận hiệu ứng trên lưới ghép chéo 49 × 49 bên trong ảnh.

Khi đã bỏ đường cộng, tách thêm tương tác chỉ đạt +0,032 [−0,318, +0,387] so P01. Khi đã tách tương tác, bỏ đường cộng vẫn đạt +0,958 [+0,386, +1,550]. Chênh hai hiệu ứng −0,209 [−0,370, −0,059] là phân tích bổ sung, không coi là xác nhận độc lập. Lớp parrot tăng 3,392 nhưng ray giảm 1,835. Giữ cả hai chiều trong từng lớp.

Hai T4 hoàn tất trong 1.651 và 1.622 giây. Độ trễ trung vị 32,8 ms cho 16 cấu hình. Cảnh báo hoán vị ở Padd do metric lệch 2,78 × 10⁻¹⁷, số vị trí thay đổi bằng 0. Đối chứng Mean đổi hai vị trí trong top 200. Giữ nguyên KD.

Mã nhánh `research/visual-patch-interaction` trong `experiments/visual_patch_interaction`. Từ gốc chạy `finish.py`, `worksheet.py P119`, `posthoc.py`. [Khóa](plan.md) · Nguồn (tệp cục bộ) · Bảng (tệp cục bộ) · [Điều kiện](decision.json) · Bổ sung (tệp cục bộ) · Ví dụ (tệp cục bộ).

## Chẩn đoán bổ sung theo hạng của ảnh đúng trong FP

Với R ảnh đúng, một cặp được sửa lấy lại 1/(R r_cũ), một cặp hỏng mất 1/(R r_mới). Tỷ số dưới đây chia chi phí trung bình mỗi cặp hỏng cho lợi ích trung bình mỗi cặp sửa. Khoảng 95% lấy lại mẫu 25 lớp với cùng chỉ số ở cả bốn tổng. Đây là phân tích hậu nghiệm chỉ trên Ext‑1.

|So FP|Sửa trừ hỏng, hạng 1–200|201–1.000|Sau 1.000|Tỷ số [CI95]|
|---|---:|---:|---:|---:|
|Qproj|751902|28059638|285879899|0.839 [0.701, 1.012]|
|P01|-2262920|-13521484|345946303|0.896 [0.803, 0.992]|
|Psham|-6016587|-51920759|572943511|1.025 [0.926, 1.136]|
|Padd|-2541801|-24693039|310267876|1.208 [1.045, 1.383]|
|Qadd|-3535766|-45683409|63776093|1.247 [1.054, 1.435]|
|Badd|-6694201|-74873762|357748004|1.293 [1.127, 1.463]|

Padd lấy lại 4,158 điểm AP, mất 3,628 do lỗi mới và mất thêm 0,289 do thay trọng số của lỗi chung. 938 trên 7.819 sketch có nhiều cặp sửa hơn hỏng vẫn giảm AP. Gộp theo hạng cũ có thiên lệch cơ hội đảo cặp. Không suy ra lỗi do nền hay cấu trúc nét từ riêng bảng này. Cần so đường truyền attention ở cùng mức cơ hội trước khi thiết kế tiếp. Số liệu (tệp cục bộ) · Khoảng ghép (tệp cục bộ).

## P01 và Psham khi quy về cùng số cặp trên Ext‑1

Với từng sketch, đặt m bằng số nhỏ nhất trong bốn số đếm cặp sửa và hỏng của hai cách đọc so với FP. Nhân m với chênh lệch giữa AP lấy lại trung bình mỗi lần sửa và AP mất trung bình mỗi lần hỏng. Đây là phép phân rã số học hậu nghiệm, không ghép danh tính từng bộ ba, không đổi thứ hạng và không đo trực tiếp hiệu ứng nhân quả của vị trí.

P01 hơn Psham 0,453 điểm ở phần quy về cùng số cặp [0,279 · 0,647], dương với 23 trên 25 lớp. Phần này gồm 0,263 do lợi ích mỗi cặp sửa và 0,190 do giảm chi phí mỗi cặp hỏng. Số cặp còn lại đóng góp −0,431, thay đổi trọng số trên cặp còn sai đóng góp −0,048. Tổng bằng −0,026 [−0,573 · 0,482]. Kết quả chỉ gợi ý cần đo trên cùng bộ ba và đối chứng có cùng độ dịch biểu diễn. Không có bằng chứng tăng mAP nhờ vị trí.

Phân rã (tệp cục bộ) · Theo sketch (tệp cục bộ) · So sánh theo cặp (tệp cục bộ). Mã trong `experiments/visual_patch_interaction` gồm `rank_price.py`, `cost_bounds.py`, `within_query.py`, `paired_price.py`, `same_budget.py`.

## P01 trừ Psham trên cùng bộ ba bị xếp sai

Phân tích bổ sung trên Ext‑1. Cố định bộ ba bằng thứ tự KD của từng mốc. Mỗi bộ ba nhận trọng số 1/(R r) tại hạng r của ảnh đúng theo mốc đó. Biên là cosine ảnh đúng trừ cosine ảnh sai. Chuẩn hóa theo độ lệch chuẩn của điểm từng truy vấn chỉ để chẩn đoán sau chấm. Không đưa vào suy luận.

|Mốc xác định lỗi|Δ biên [CI95]|Δ biên chuẩn hóa [CI95]|Δ điểm AP lấy lại [CI95]|Δ điểm AP mất mới [CI95]|
|---|---:|---:|---:|---:|
|FP|-0.00121 [-0.00420, +0.00169]|-0.02261 [-0.04849, +0.00313]|-0.86250 [-1.49175, -0.27170]|-0.88432 [-1.34316, -0.45656]|
|CLIP|-0.01199 [-0.01584, -0.00831]|-0.04170 [-0.06270, -0.02145]|-0.19438 [-0.43426, +0.02788]|-0.24461 [-0.56503, +0.04117]|
|Qproj|-0.00118 [-0.00413, +0.00170]|-0.02338 [-0.04801, +0.00147]|-0.99516 [-1.56851, -0.49238]|-0.92370 [-1.46737, -0.42215]|

Số liệu (tệp cục bộ) · Mã `same_errors.py`. Ba tập bộ ba phụ thuộc nhau. Chỉ mốc FP được dùng khi phân rã cùng số cặp.

P01 so với Psham lấy lại ít hơn 0,8625 điểm từ các lỗi FP, tránh mất 0,8843 điểm do lỗi mới và mất 0,0482 do đổi trọng số các lỗi chung. Tổng −0,0264. Chênh biên trên cùng lỗi FP có CI95 chứa 0. Không giữ giả thuyết rằng đúng vị trí giúp tăng mAP. Bước kiểm tra tiếp theo trên Ext‑1 cần giữ cố định mức dịch vector và so trên cùng lỗi gốc.
