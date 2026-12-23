# Cạnh tranh quanh ảnh nguồn

Trên Ext‑1, m và a như route_rank. Tách chính xác thứ hạng nguồn thành 1 + số cùng lớp đứng trước + số khác lớp đứng trước. Xét thêm trường hợp coi bằng điểm là nửa thắng, không xóa photo trùng. Đo cả thứ hạng trung bình chuẩn hóa theo số đối thủ, MRR và xác suất đứng trong 10 ảnh đầu riêng trong lớp. Với chỉ báo top 10 trên gallery, phân rã Shapley hai nhóm theo cả hai thứ tự thay đổi số đứng trước giữa mm và aa. Đối chứng bằng kỳ vọng chọn đều một ảnh nguồn khác cùng lớp có sketch làm mục tiêu. So sánh mất lợi thế riêng của nguồn, tránh đồng nhất đổi tỷ lệ top 10 với mất thông tin instance.

Cần hiệu âm ở MRR trong lớp và top 10 trong lớp của ảnh thật so với ảnh ngẫu nhiên, dương ở số đối thủ cùng lớp vượt ảnh nguồn, với CI 95% bootstrap lớp 5.000 lần seed 42 để gọi suy giảm rộng. Nếu chỉ ở top đầu thì giới hạn kết luận. Tách tương tác aa − am − ma + mm.
