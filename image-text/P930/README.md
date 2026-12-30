# P930–932 · Quan hệ giữa các patch có phân biệt được cặp sát điểm?

Đối chiếu AP từng sketch với P897. Lưu conv1 trước trao đổi thông tin và đầu vào attention block 7. Mẫu 1.000 / 840, DD và P376, đủ gallery. So hit đầu tiên có hai ảnh sai kẹp trong 0,05 log điểm, nội suy theo điểm. P376 có 1.000 / 476 bộ ba. Tỷ lệ chọn đúng với conv1 ở P931 là 50,20 / 47,90%. P932 so tương quan Gram bỏ đường chéo đạt 54,00 [48,6, 59,5] / 49,79 [43,93, 55,06]%. Loại cả hai. P932 đo quan hệ sau khi ghép từng patch, chưa che thật sự ngữ cảnh. Không gọi đó là dự báo độc lập. P931b sửa trừ bool trong P931. [Số P931](effects931.csv) và [P932](effects932.csv).

Bootstrap ghép lớp 10.000 seed 42, chỉ mẫu phát triển. Xem plan, report và dữ liệu NPZ cùng thư mục.
