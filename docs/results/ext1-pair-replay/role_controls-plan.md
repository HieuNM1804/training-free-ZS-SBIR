# Phản chứng cho hiệu ứng của độ dịch chuyển

Ext‑1 phát triển, research/depiction-role-prior trên e04f01ef. Hậu kiểm khi D đạt 76,519 và log prior của đối chứng M có biên độ lớn hơn D. Không dùng đối chứng để thay công thức, không chọn siêu tham số. Giữ T, O, hai câu gốc, tính toán từng ảnh riêng. Trên tất cả 32.875 tên, gán đúng đa tập giá trị log prior của D theo thứ tự của từng kiểm soát. Dùng trung bình khi khóa sắp xếp hòa, ngoại trừ cách sắp ngẫu nhiên seed 42. Không dùng dữ liệu ảnh khi gán prior.

- M cùng phân bố dùng thứ tự của t_s + t_p thay cho hiệu.
- L cùng phân bố dùng tỷ số kernel mật độ trên một chiều ‖t_s − t_p‖/√2, giữ đúng hệ số 100.
- BPE cùng phân bố dùng thứ tự ngược ID token, một proxy thô cho độ phổ biến trong quá trình ghép.
- Ngẫu nhiên giữ nguyên số từ và biên độ để kiểm định tác dụng của riêng việc làm lệch prior.

Kiểm tra thêm cận điểm hòa của D và từng đối chứng. Tái lập D với một bộ mã hóa độc lập về cách tính, cùng công thức, lô 64 và KD-SBIR. Đo xác suất trùng từ trên ảnh đúng và ảnh sai, mAP và P@100. So theo từng truy vấn với N, W0, B1 và B1 × W0 của Ext‑1. Báo 95% bootstrap lớp, 5.000 mẫu seed 42, bao gồm cận đồng thời theo hiệu nhỏ nhất so với cả bốn đối chứng. Không chấp nhận giải thích do hướng dịch chuyển nếu D không hơn M và L đã khớp phân bố. Nếu D không ổn định với B1 × W0 thì không nhận đạt mục tiêu phương pháp, dù từng cơ chế con có tác dụng. Không chuyển split.
