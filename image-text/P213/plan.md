# P213 · Cùng cặp ảnh buộc phải đổi theo hai chiều

Khóa 2026-12-26T15:08:45.137707. P212 kiểm tra hai biên cosine. H2 đạt trên VisualCross, H1 trượt khi chỉ thay profile sketch. P136 có ID cặp mẫu của CLIP và FP. Phép kiểm tra này không cần ID từng cặp. Chỉ dùng thứ tự KD đã chấm ở P206 và P207 trên Sketchy Ext-1. Đã xem tổng chuyển hạng và AP, chưa tính phân bố các cận.

Giả thuyết cạnh tranh là áp một biến đổi tăng bất kỳ cho từng hàng, rồi cộng một mức ưu tiên riêng cố định cho mỗi photo nhân hệ số dương tùy sketch, tái lập được thứ tự toàn phần KD. Gọi M là số cặp dương âm mỗi lớp. Nếu X cặp có ưu tiên nghiêng về dương, số cặp được sửa mỗi sketch không thể vượt X, số cặp hỏng không thể vượt M trừ X. Tối thiểu hóa số thay đổi cặp, số sketch và tổng phần tăng AP dương phải bỏ, riêng từng đại lượng. Tính cả số ID cặp mâu thuẫn tối thiểu từ cực trị. Không suy diễn thứ tự trước làm tròn hay quy gán gain mAP.

H1 PProfile sang Best202 và H2 VisualCross sang Best202. Đòi cận dưới bootstrap theo lớp 95% dương cho phần số thay đổi cặp không giải thích được, ít nhất 17/25 lớp có xung đột, đối chứng NativeQOff sang CLIP ở P207 bằng 0. Báo riêng QProfile, CLIP, Psham và SketchOn sang Best202. Seed 42, 10.000 lượt. Không dùng kết quả điều chỉnh bất kỳ điểm nào.
