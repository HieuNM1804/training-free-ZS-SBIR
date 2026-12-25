# P150 · Mất phân biệt nguồn ở phía nào?

Đăng ký 2026-12-25T13:31:40.825424 trong khi P147 đang chấm. P149 cho thấy attention 11 đi kèm mất 2,11 điểm AUC ảnh nguồn. Đã biết hàng biên B10 và A11. Chưa xem hai hàng chéo trên dữ liệu P147. Phép thử tận dụng bảng P147, không thay đổi quy tắc giữ P147.

Từ B10 (B) tới A11 (A), phân tách tác động đổi sketch trước AB−BB, đổi photo trước BA−BB và tương tác AA−AB−BA+BB. Dự đoán H1 phía photo mất AUC trong lớp nhiều hơn sketch, làm giảm I nhiều hơn. Đòi cận trên âm của BA−AB trên hai đại lượng. H2 nếu cùng nguyên nhân gây lỗi giữa lớp, còn phải có cận trên âm trên C, AP ngoài nguồn và mAP@all. Xét thêm ba loại lỗi đã đúng ngay ở B10, lỗi có cả ở FP và lỗi có ở CLIP. Chỉ công bố tập con mà dữ liệu đã lưu cho phép nhận dạng. Đối chứng thông qua tái phân bổ trọng số đều 2.500 nguồn. Không đổi ngưỡng nếu H1 hay H2 sai. Chỉ tính toàn bộ khi 142 phần khớp kết quả cuối hai GPU và P144. Bootstrap theo lớp 10000 lần seed 42. Chỉ chẩn đoán.
