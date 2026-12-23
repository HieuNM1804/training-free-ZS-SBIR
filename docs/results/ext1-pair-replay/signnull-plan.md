# Chẩn đoán trùng độ lớn sau khi đã giữ bằng chứng bậc hai

Kiểm tra giả thuyết mới trên Ext‑1, sau polarity. Dấu ngược dự đoán ở lượt trước có thể do ảnh sai có nhiều năng lượng ở cùng tọa độ với sketch, dù dấu không liên quan. Dùng G = tổng sᵢsᵢᵀ của các thông điệp sketch, p là photo chuẩn hóa, T = pᵀGp. Nếu thay dấu từng chiều photo độc lập với xác suất đều, kỳ vọng T chính xác bằng D = diag(G)·p². D có thể lớn ở cặp sai dù cùng T. Cơ sở trực chuẩn chung giữ T nhưng thay D.

Ghép mỗi photo đúng với hai photo sai cùng sketch ở cùng T, nội suy như head_pairs. Chuẩn hóa T bằng chuẩn Frobenius của G trước khi ghép để giữ thang đo cosine của B-CNN thô. Hai dung sai 0,001 và 0,0001. Tính log D của hai âm nội suy trừ log D của dương. Đối chứng Hadamard và QR như polarity. Đo mức vượt 50% khi xếp đúng theo D thấp hơn. Đo thêm trường hợp đảo sketch và photo, mỗi miền vẫn có 49 ô khi là truy vấn. Không chấm phương pháp.

Chỉ chuyển sang MVP nếu cả hai dung sai cho cận dưới 95% dương của chênh log D, xác suất thắng trừ 0,5, và ưu thế log D trên cả hai đối chứng xoay ở phía sketch. Yêu cầu thêm ưu thế xác suất thắng của phía sketch so với phía photo với cận dưới dương. Bootstrap theo 25 lớp 5.000 lần seed 42. Phép sàng lọc là hậu nghiệm đối với polarity và không biện minh nhân quả hoặc tính mới. Nếu trượt không đổi hàm chuẩn hóa để cứu.
