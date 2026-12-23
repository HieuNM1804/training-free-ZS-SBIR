# Tín hiệu ở cùng cosine có dự báo lớp nào được lợi không?

Phân tích giải thích sau khi biết điểm trung bình của sketch, photo, symmetric và global. Chưa xem ảnh hưởng theo lớp của ứng viên. Không dùng kết quả để đổi phương pháp, ghép điểm hoặc chọn lớp. Chỉ kiểm tra hai đại lượng chính phía sketch của [chẩn đoán](support-protocol.md) và mối liên hệ với thay đổi AP so với fixed.

Dùng hai nửa [tách nguồn](disjoint.md) đã lưu, hoán đổi thứ tự rồi lấy trung bình. Cho mỗi nguồn một trọng số trong lớp. Dùng nửa A của mỗi lớp để đo tỷ lệ đối tác đúng có **ít** ô ủng hộ hiệu dụng hơn hoặc **nhiều** đóng góp trái dấu hơn. Đây là phần bù của xác suất thắng ban đầu, hòa tính một nửa. So hai tỷ lệ với mức tăng AP trung bình của ứng viên ở nửa B. Hệ số Spearman theo 25 lớp, khoảng Bonferroni đồng thời cho hai giả thuyết, 50.000 bootstrap lớp ghép cặp seed 42. Xếp hạng lại trong từng mẫu, đồng hạng nhận hạng trung bình. Không coi 50 nửa lớp là 50 mẫu độc lập. Kiểm tra riêng dấu ở từng chiều. Phép đo sử dụng cùng gallery, cùng lớp, cùng tập phát triển, không chứng minh quan hệ nhân quả hay tổng quát hóa.

Kiểm tra riêng cận AP của các cặp gần bằng điểm trên cùng truy vấn theo [chứng minh](support-bound-protocol.md). Dùng trọng số đều từng truy vấn khi tính mAP và bảng theo lớp để khớp evaluator. Tách khỏi đối chiếu cân bằng theo nguồn nêu trên.
