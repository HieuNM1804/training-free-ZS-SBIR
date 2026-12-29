# P581–P583 · Biên độ của từng vùng và lược bỏ

P580 đổi cả hướng tổng hợp head lẫn chuẩn hóa từng vùng. P581 tách hai yếu tố. Gọi Cᵢ là đóng góp patch i sau trọng số theo head và phép chiếu tuyến tính, mᵢ là trung bình attention qua head. FP chuẩn hóa tổng Cᵢ. H dùng mᵢ thay trọng số riêng của từng head. N giữ hướng Cᵢ và thay biên độ bằng mᵢ. So với FP cùng mẫu 70,15 / 64,68, H phía sketch làm mất 0,69 / 0,65 điểm. N phía sketch mất 2,50 / 3,89, còn N phía photo tăng 0,28 / 0,55. Hiệu N sketch trừ N photo là −2,78 [−3,78, −1,75] và −4,44 [−6,94, −2,27]. Không đủ ngưỡng để phát triển N phía photo. [Bảng](ab581.csv).

[P582](ab582c.csv) dùng hiệp phương sai I + ∑ Cᵢ Cᵢᵀ cho độ lệch do thiếu vùng. Chênh −2,79 / +1,13. Khi bỏ log định thức còn −0,02 / +0,09. [P583](ab583.csv) lấy kỳ vọng trên các nửa mặt phẳng của lưới 7×7. Mất 0,49 / 1,77 và thua bố cục tráo. Loại cả hai. Chuyển sang [P584–P590](../P575/README.md) để tách nhận dạng ảnh nguồn khỏi lớp.

Chạy `python report.py` và `python compare.py ab582c ab583`. Bản ab582 ban đầu lỗi CUDA. Bản ab582c giải hệ trên CPU Kaggle với sai số tái tạo dưới 6e−7. [Bằng chứng](evidence.json).

## P591 · Biên độ đóng góp và vị trí

Cố định hướng đóng góp từng patch, chỉ tráo độ lớn giữa các vị trí đối xứng sao cho cùng khoảng cách đến tâm. Bảo toàn tập giá trị trong từng nhóm, giữ nguyên ảnh đầu vào. [P591](ab591.csv) cho chênh AP của can thiệp sketch so với photo −6,11 [−9,38, −3,08] / −12,16 [−16,91, −7,61]. Trọng số đúng vị trí quan trọng hơn ở sketch trong phép thử này. Chưa tách được cấu trúc nét vẽ khỏi nền trắng. Xem [kiểm tra độ ổn định](stability591.csv), tái lập bằng `python compare.py ab591` và `python stability.py`. Chỉ dùng mẫu P575. Không chọn cấu hình theo kết quả.
