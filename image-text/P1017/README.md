# P1017 · Kiểm tra tính độc lập của P1014 từ RGB

Đây là hậu kiểm P376. Mỗi split khởi động lại 5 lần. A là sketch đầu, B ở giữa danh sách. Chạy A, A–B–A và B–A trên gallery gốc. Đổi thứ tự truy vấn và khởi động lại cho điểm giống tuyệt đối với cùng gallery trên hai truy vấn kiểm tra. Mọi tiến trình đều từ chối batch 2 ở hàm score và từ chối mở lại mã sau khi khóa. Bản P1017 thêm kiểm tra kích thước ngay trong hàm score, P1014 dùng giao thức pipe cố định.

Đổi thứ tự gallery với seed 42, thử riêng 8.000 photo và thêm phần còn lại. Trên các ID giữ lại, chênh lệch điểm tối đa 2,143e-8 / 4,424e-9, độ đảo tối đa dưới 5,46e-12. Top 200 không thay thành viên. Cùng quy mô đầy đủ, AP thay đổi tối đa 2,667e-6 / 2,184e-9, trong dung sai đã đặt. Không tuyên bố đồng nhất bit khi đổi gallery. Tập nhỏ chỉ phục vụ kiểm tra. Không đổi benchmark. Thời gian 384,4 / 314,0 giây.

[Đăng ký](plan.md) · [Kết quả](audit1017.csv). Chạy p1017.py sau P1014, p1017c.py trên Kaggle rồi report1017.py. Kiểm tra này không chứng nhận phương pháp tương lai.
