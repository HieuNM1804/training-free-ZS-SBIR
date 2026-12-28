# P371 · Chọn theo nhất quán ngữ nghĩa

Loại. Dùng đầu ra 23 trạng thái P350 trên cùng một ảnh, không gộp kết quả. Pilot 1.000 / 840 truy vấn toàn gallery. Khi giữ cố định dãy xác suất trong phép chọn, chỉ đạt 48,238 / 43,284, giảm 28,185 [−32,249, −24,276] và 31,224 [−36,876, −25,254] so với DD. Thêm 12 / 4 lượt trúng và mất 337 / 260. Chỉ cứu 1 / 0 tên ngoài 512. Tráo embedding từ trước khi chọn đạt 48,618 / 50,027. Chọn theo entropy đạt 63,692 / 57,558. Không có lý do để tinh chỉnh.

AUC chọn đúng giữa một can thiệp có ích và một có hại trong cùng sketch là 0,589 [0,547, 0,633] / 0,510 [0,479, 0,539]. 899 / 551 sketch đủ hai loại can thiệp. AUC cặp lớn hơn 0,5 trên Ext-1 không đủ để tin cực đại khi chọn giữa 23 ứng viên. Với dãy xác suất khóa ở cả bước đánh giá như P370, AUC còn 0,580 / 0,505. Không được kết luận độ tương đồng ngữ nghĩa của các từ tương đương tính đúng của chúng. Chạy launch.py, fetch.py, report.py với cache P350 và P351. Tất cả tập top 32 được kiểm tra với P350.
