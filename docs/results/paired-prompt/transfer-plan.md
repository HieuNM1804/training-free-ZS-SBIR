# Kiểm chứng độc lập sau sàng lọc hướng truyền phiếu

23/12/2026. Thử nghiệm direction-plan đã kết thúc trên Ext-1, giữ nguyên khóa gộp 20 ảnh trước. Vòng xác nhận mới có khóa riêng. Chỉ chọn bằng kết quả Ext-1. Đã thấy điểm các phương pháp khác trên Ext-2 và TU. Đây là chuyển giao có lặp trên benchmark. Cấm sửa theo kết quả hai tập này.

Giữ 256, 256, β=0,5 trên cả hai tập. Ứng viên duy nhất là reverse1 sau một vòng vì trên Ext-1 vượt reverse10, forward1, arithmetic và correct1 về mAP và P100. Ba đối chứng có cùng khởi tạo Z, cùng CLS, cùng top 256, không dùng lớp. So Z, forward1 và correct1. Đã có điểm arithmetic riêng. Đo mAP@200/P200 trên Ext-2 và mAP@all/P100 trên TU. Không dùng K theo từng bộ của ICFRR. Ưu tiên mAP và báo cả trường hợp kém. Dùng bootstrap 5.000 theo lớp seed 42. Giữ nguyên KD-SBIR, ảnh và tên CLIP.
