# Kiểm tra phần đổi trọng số bằng ghép đôi bất biến

18/12/2026 · `research/patch-mlp-secant` · e04f01ef40504c31c564b8cfdf6853175ac83488 · Kaggle T4, chỉ chẩn đoán Ext‑1 phát triển, không đổi phương pháp. Tiếp nối [phân rã](role_jensen.md) và [đối chứng ghép đôi](role_preference.md). Giữ nguyên quy tắc RGB, CLIP, mọi ảnh trùng. Nhãn chỉ ở bước phân tích cuối. Không sử dụng các truy vấn khác khi truy hồi.

Hai ảnh nguồn i, j và hai sketch qᵢ, qⱼ tương ứng. Cho h là M, log K hay J. Xét D(h)=h(qᵢ,i)+h(qⱼ,j)−h(qᵢ,j)−h(qⱼ,i). Vì phần riêng từng ảnh hủy chính xác, D(M)+D(J)=D(log K), bất biến với mọi mốc logits và hằng số cộng theo hàng hoặc cột. Trung bình cân từng cặp nguồn, mỗi cặp tính hết các cặp sketch. Đo riêng xác suất D>0 (hòa nửa) và trung bình D trong cùng lớp, đối chứng khác lớp. Xét cả mức thắng đơn lẻ của M và log K trên cùng nguồn. Đơn vị lấy mẫu là lớp. Khi so khác lớp, cân mỗi cặp bằng tích hai số lần lấy lớp, loại cặp cùng lớp. CI95 bootstrap ghép 25 lớp 5.000 lần seed 42.

Nếu log K giảm độ đúng ghép đôi trong lớp so với M qua CI, kết luận J làm mất thông tin về cặp theo phép đo này. Nếu ghép đôi tăng trong khi lựa chọn đơn lẻ giảm qua CI, cần giải thích ưu tiên chung giữa các photo. Nếu D trung bình và phần trăm thắng trái dấu, báo cả hai. Không suy ra mAP từ phép ghép, không dùng điểm ghép khi truy hồi.
