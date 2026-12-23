# Bản vẽ dự báo lớp nhầm của cả hai đầu đọc

[Kế hoạch](rival_word-plan.md) · [Mã](../../../experiments/ext1_pair_replay/rival_word_report.py) · [Bảng](rival_word.txt) · [Kiểm soát AP](rival_match-plan.md) · [Mã ghép cặp](../../../experiments/ext1_pair_replay/rival_match_report.py) · [Bảng ghép cặp](rival_match.txt)

Ext‑1 phát triển, `research/shared-token-gain`, nền e04f01ef40504c31c564b8cfdf6853175ac83488, kết quả Tesla T4 phân tích lại bằng CPU. Trong 2.830 cặp từ 786 nguồn, mức trùng lớp sai theo chi phí vượt tráo bản vẽ 5,80 [4,55, 7,47] điểm phần trăm cho F, 5,95 [4,77, 7,47] cho Gram và 12,17 [10,13, 14,27] cho W0. Loại nhóm đơn khỏi dự báo vẫn dương cả 24 lớp đủ điều kiện. Chia đôi gallery chỉ tách dữ liệu dự báo, không tách khỏi dữ liệu đo lỗi.

Khi ghép theo độ khó cả Gram và F, còn 537 cặp của 254 nguồn. Các chênh là 3,62 [2,77, 4,62], 3,70 [2,87, 4,58] và 8,21 [6,53, 10,07]. Trên 3.217 sketch thiếu từ ở lớp đúng nhưng có từ ở lớp khác, các lớp mang từ dự báo chiếm 4,08, 3,77 và 4,43 điểm mất tính trên toàn bộ benchmark. Đây là tương quan trên tập con chọn sau đánh giá, chưa xác nhận hướng nhân quả hay cải thiện mAP.

## Tách đóng góp trực tiếp của photo mang từ dự báo

[Cận AP](rival_bound-plan.md) · [Mã](../../../experiments/ext1_pair_replay/rival_bound_report.py) · [Kết quả](rival_bound.txt) · [Cận số cặp đảo](rival_pairs-plan.md) · [Mã](../../../experiments/ext1_pair_replay/rival_pairs_report.py) · [Kết quả](rival_pairs.txt)

Giữ tất cả photo và thứ hạng, chỉ trừ mức đóng góp dương lớn nhất có thể từ ảnh mang một trong hai từ dự báo. Với chi phí AP, cận dưới cho hiệu ứng còn lại là 2,56 [1,97, 3,14] ở W0. Ở Gram là −0,19 [−0,92, 0,55] và F là 0,13 [−0,55, 0,84], chưa đủ kết luận. Cận âm không xác nhận hiệu ứng âm.

Khi đếm đều cặp đảo hạng, trên F đầy đủ quan sát 4,15 điểm phần trăm trùng lớp vượt hoán đổi. Cận dưới còn 2,23 [1,67, 2,83] và ở 537 cặp ghép theo AP còn 1,09 [0,42, 1,70]. Khi dùng V trước MLP11 ở cả hai miền và giữ K cuối, cận là 1,68 [1,22, 2,09]. Với mẫu số là mọi cặp đúng sai, cận tương ứng trên toàn mẫu là 0,223 [0,175, 0,272] và 0,166 [0,123, 0,207]. Tín hiệu vẫn có khi bỏ tác động trực tiếp của MLP11 lên V. K vẫn qua MLP11 nên chưa định vị được nguồn gốc ở block sớm hơn. Không có cận thay đổi nào xác nhận vai trò riêng của sketch hoặc photo. Kết quả đếm cặp không thay thế mAP.

## Chi phí tối đa từ các ảnh dự báo trên Gram

[Thiết kế](rival_budget-plan.md) · [Mã](../../../experiments/ext1_pair_replay/rival_budget_report.py) · [Kết quả](rival_budget.txt)

Tổng chi phí theo từng cặp lớp khớp bảng ảnh với sai lệch tối đa dưới 2 × 10⁻¹³. Lấy cận chặt hơn theo lớp nâng cận toàn mẫu từ −0,188 lên 0,132 [−0,630, 0,897]. Với ghép AP là −0,928 [−1,833, −0,246]. Vì các cận dưới chưa đủ dương, cần phân rã chính xác chi phí theo từ của photo trên từng truy vấn trước khi gán phần còn lại ở Gram cho một hiệu ứng chung. Không suy giảm AP nếu loại trực tiếp ảnh khỏi gallery. Chưa có dữ liệu chỉ vị trí nền hay mặt nạ vật thể để xác nhận giả thuyết về nền.

## Ràng buộc trực tiếp từ AP và P@100 của từng truy vấn

[Đo P@100](../../../experiments/ext1_pair_replay/rival_top_report.py) · [Bảng](rival_top.txt) · [Đo thêm AP](../../../experiments/ext1_pair_replay/rival_ap_report.py) · [Bảng](rival_ap.txt) · [Kế hoạch đo trực tiếp](rival_direct-plan.md)

Đây là phân tích bổ sung sau khi xem kết quả. Với ảnh đúng thứ j, t là số ảnh sai đứng trước, k là số photo mang một trong hai từ ở lớp đang xét. Chi phí tác động trực tiếp tối đa trên ảnh đúng đó, trước khi chia số ảnh đúng, là min(k,t)/(j+t). Nếu h ảnh đúng trong 100 hạng đầu, t không quá 100−h khi j≤h và không dưới 100−h khi j>h. Từng số hạng đạt cực đại tại t gần k nhất trong khoảng hợp lệ.

Đặt l=t/(j+t). Chi phí tối đa bằng min(l,k(1−l)/j). Nếu tổng l cần thấp hơn tổng ở các đỉnh, giảm một đơn vị l mất ít nhất một đơn vị mục tiêu. Nếu tổng cần cao hơn, phân bổ phần vượt cho các j lớn nhất trước vì chi phí biên k/j nhỏ nhất. Bỏ ràng buộc nguyên và thứ tự nên vẫn là cận. Đã kiểm tra mọi chuỗi tám phần tử trên ba loại và mọi ngưỡng.

Cận dưới Gram sau kết hợp theo lớp và ngân sách từng ảnh là 0,76 [0,03, 1,48] với P@100, 1,38 [0,63, 2,09] khi thêm AP. Trên 537 cặp ghép, cận với cả hai là 0,71 [−0,24, 1,42]. Chưa thỏa yêu cầu kết luận trên cả hai nhóm. Không coi các phép siết cận là các thí nghiệm độc lập.
