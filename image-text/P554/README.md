# P554 · Dùng CLS gốc kiểm tra từng cách đọc patch

Loại. Trên 1.000 / 840 sketch P350, DD đạt 76,423 / 74,508. Chọn một trong 32 hoán vị attention P538 bằng KL so với CLS nguyên bản sau khi loại từ đề xuất khỏi hai phân bố. Truy hồi dùng lại đủ 32.875 từ, beta 90, dot với toàn bộ photo DD. Không dùng nhãn để chọn. Kết quả 71,684 / 69,803. Chênh −4,739 [−6,085, −3,385] / −4,705 [−7,189, −1,997] điểm. CI ghép cặp theo lớp 10.000 lần seed 42.

Đổi tham chiếu làm đổi 92,1% / 91,5% quyết định so với P538. Thêm 24 / 34 tên thật vào top 32 nhưng mất 94 / 79. Xem loss.csv để tách đóng góp theo nhóm. oracle_gate chỉ cho phép chọn sau khi biết AP thật, là trần chẩn đoán trên mẫu. Chưa xác lập lỗi nhân quả của CLS hay text encoder.

Sau P525 và P538–539, chạy start.py native554b, chờ encoded.json, run.py launch, run.py check, report.py, verify.py, loss.py. Kiểm soát DD tái lập đúng các lựa chọn P538. Sai số AP tối đa so với P539 dưới 0,010 điểm. Bản native554a thiếu IDBITS dừng trước khi chấm.
