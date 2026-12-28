# P274 · Kiểm tra chọn từ trên ảnh khác

Giữ nguyên suy luận P261, gồm điểm trên toàn bộ gallery có ảnh trùng. Chỉ trong evaluator, gán photo theo bit đầu SHA256 của RGB đã nạp, để cùng RGB ở cùng nửa, không bỏ hoặc gộp ảnh. So AP của từ tốt nhất chọn bằng nhãn nửa kia với Route và từ tốt nhất tại cùng nửa, rồi đổi vai. Giữ AP@all và @200 trên từng nửa làm chẩn đoán, tuyệt đối không công bố là điểm benchmark. Nếu lợi thế mất quá nửa, không lấy oracle cùng tập làm động lực cho phương pháp chọn từ. Kiểm tra chéo 40 sketch/lớp, bootstrap theo lớp. Đây vẫn là chọn có nhãn, không phải thuật toán hợp lệ.

## Tổng kết

Đổi nửa để chọn từ bằng nhãn giữ 98,96% và 94,71% lợi thế. Kết quả AP trong validation.csv. Chỉ dùng P277 cho precision chéo. precision_diagnostic.csv dùng precision trên gallery đầy đủ và không phải kiểm định chéo.
