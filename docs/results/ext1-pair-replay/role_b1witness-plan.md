# Có thấy tọa độ lật thứ hạng mà không biết lớp hay không?

22/12/2026 · `research/b1-risk-weighted-witness` · [Phân rã trước](role_b1duel.txt) · Ext‑1 phát triển. Lặp đúng cùng thứ hạng, cùng số ngẫu nhiên và nhóm 111 trên 601 tên trong [phép tách K,C,M](role_b1duel-plan.md). Một từ ngoài cặp đủ lật K+C không bảo đảm bỏ nó khỏi toàn bộ 601 tên sẽ sửa thứ tự. Nhiều từ ngoài cặp có thể cùng lật được thứ tự.

Đối với từng cặp (q,g), từ đứng đầu tích k(g) = argmax pᵢ rᵢ(g) dùng được mà không cần biết nhãn. Ở B1, rᵢ có thể âm. Xét các đảo hạng trong nhóm chỉ M đủ lật K. Gọi k⁻=k(b) là tên của ảnh sai, k⁺=k(a) của ảnh đúng. Xét năm biến cố.

1. k⁻ nằm ngoài cặp tên i,j của chẩn đoán và đủ để lật K+C khi thêm riêng nó.
2. k⁻ nằm ngoài cặp và nếu bỏ riêng đóng góp song phương của nó, giữ tất cả hệ số chuẩn hóa thì dấu toàn bộ đổi về đúng. Đây là điều kiện cần theo nghĩa phản thực cục bộ cho một đảo hạng.
3. Cả 1 và 2. Đo thêm trần cho trường hợp 2 được chọn bất kỳ từ ngoài cặp khi biết cả hai ảnh lẫn nhãn. Bỏ đóng góp nhỏ nhất có dấu cho chênh đúng trừ sai là tối ưu trong phép này.
4. k⁻ cũng đứng đầu tích trên ảnh đúng hoặc đứng đầu p của sketch hoặc đứng đầu r của ảnh sai. Báo từng điều kiện riêng.
5. Từ k⁻ nhận đáp ứng dương ở ảnh đúng, và khi chọn ngẫu nhiên một ảnh đúng khác lớp với b nhưng cùng lớp với a, xác suất k⁻ đứng đầu trên ảnh đó. Với biến thứ hai, đo trên toàn bộ ảnh đúng của truy vấn, gồm a. Đo thêm xác suất k⁻ đứng đầu trên một ảnh sai bất kỳ cùng lớp với b để xác định liệu đây chỉ là ưu tiên chung. Tính tần suất sau khi có điểm.

Chỉ gọi k⁻ là chỉ báo có độ bao phủ cao nếu trong nhóm chỉ M đủ, điều kiện 3 chiếm hơn nửa phí qua CI95, và chiếm hơn nửa cả khi yêu cầu k⁺ khác k⁻. Báo riêng phí còn lại khi điều kiện 3 đúng cùng k⁺ khác k⁻. Không dùng các phản thực để trả kết quả truy hồi. Việc biết một từ đủ và cần cho một lỗi không xác định trường hợp nào là lỗi trong các cặp chưa biết nhãn. Không lấy mức mất AP tương ứng làm mức tăng khả thi. Xác minh tái hiện số mẫu đúng từng truy vấn, bootstrap cụm lớp như trước.
