# Dấu hiệu yếu có thể quyết định thứ hạng

23/12/2026 · `research/source-excluded-kernel` · nền `4922e206` · Sketchy Ext‑1 phát triển, CLIP ViT-B/32 đóng băng. B1 601 tên T4 0, Z 32.875 từ T4 1. Giữ nguyên 14.179 sketch và 17.100 photo. Bootstrap 5.000 lần theo lớp, seed 42. Không dùng các đối chứng có nhãn để suy luận.

| Biểu diễn sketch | B1 | Z |
|---|---:|---:|
| Đầy đủ | 68,80 | 75,10 |
| Giữ hai tên đầu | 63,37 | 62,87 |
| Bỏ hai tên đầu | 57,44 | 68,26 |
| Giữ hai tên đầu, hoán vị phần còn lại | 58,45 | 51,94 |

[Chia phân bố](role_posttwo.txt) · [Bỏ từng từ](role_tailword.txt) · [Cận](role_confselect.txt). Trong các sketch có tên lớp ở hạng 11–32, xóa tên đó gây mất thêm 5,77 điểm AP ở B1 (754 sketch) và 16,91 ở Z (1.819 sketch) so với xóa một trong hai tên kề. Quy chênh này về toàn tập bằng cách gán 0 ngoài nhóm được 0,31 và 2,17 điểm. Đây là tổn thất khi phá bằng chứng. Chưa có cách nhận diện và phục hồi khi không biết nhãn. Cận chọn giữa ba hàng đầu theo bốn khoảng của một trong ba tín hiệu tự tin riêng từng lớp là +1,01 và +0,47. Loại bộ chọn này.

[Ghép photo](role_photopairs.md) · [Đổi dãy giá trị](role_photolevel.txt) · [Tách lớp và tên](role_photoblock.txt). Với Z, ghép ngẫu nhiên dãy giá trị theo cả lớp và tên đầu mất 0,047 điểm. Ghép chỉ theo tên mất 0,084 và chỉ theo lớp mất 1,164. Chênh 1,080 [0,750, 1,433]. Chỉ 230 ảnh đổi lớp ở đối chứng cùng tên nên chưa kết luận tên đủ thay cho lớp. B1 chênh 0,081 [−0,195, 0,338]. Kết luận này giới hạn ở một seed hoán vị và gallery cố định.
