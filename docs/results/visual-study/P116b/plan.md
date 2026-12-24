# P116 · Khi chọn patch và ghi cùng một tín hiệu

Khóa 2026-12-25T01:42:14.263473+07:00 trước chạy. CLIP B/32 gốc 30,161. P108 đổi query 63,739 → 69,159 khi bỏ CLS và chỉ đọc 49 patch. 23,210 điểm lỗi chung của FP/Qproj/QM, 16,956 sau hạng 1.000. P110 còn tương tác khi quay CLS. P115 loại giả thuyết chỉ dựa vào biên thô. Hỏi một phần cụ thể của value có ghi quá nhiều tín hiệu được ưu tiên bởi chính logit của head không.

Với từng ảnh, head block 12, l là 49 logit trừ trung bình, a = softmax(l), V là 49 value của đúng head đó. U là phân bố đều. Đặt h=l/‖l‖ (0 nếu mọi logit bằng nhau). Giữ Q, K, a, thay V bằng (I−hhᵀ)V. Đọc đúng aᵀV mới, nối head, chiếu như FP và cosine. Khử một chiều trên trục patch, giữ nguyên trung bình. Vì aᵀl = KL(a‖U)+KL(U‖a), một hướng trong V được ghi với hệ số luôn không âm. Dấu này không đảm bảo nó gây hại. Phép toán tương đương trọng số có dấu a−hhᵀa. Không tuyên bố giữ nguyên ảnh hưởng hiệu dụng của patch.

Giả thuyết H. Tín hiệu trùng làm hại truy hồi do lệch sketch và photo, tác hại lớn hơn khi CLS còn điều khiển chọn patch. Can thiệp chính Fcut áp dụng hai phía FP. Các đối chứng là chỉ sketch, chỉ photo, NP và Ncut với query tự nhiên, chỉ giữ trung bình, chỉ giữ trung bình và phần bị cắt, tráo vị trí phần bị trừ, giữ cùng độ lệch góc về phía trung bình và giữ cùng norm phần lệch khỏi U. P01, Psham, Qproj và CLIP chạy lại. Không chọn đối chứng làm ứng viên.

Giữ H khi Fcut hơn cả FP, Qproj, P01, Psham ≥2 điểm mAP từng mốc, CI95 ghép lớp dương, mọi lần bỏ một lớp tăng. Thắng các đối chứng tráo, góc, độ lớn với CI95 dương. ΔAP Ncut−NP > Fcut−FP với CI95 dương. So FP cần sửa nhiều hơn hỏng, ảnh đúng vào 200 nhiều hơn ra, AP ngoài ảnh đúng đầu tăng, biên ở bộ ba FP sai sau trọng số AP tăng cả thô và chuẩn hóa. Yêu cầu tái kiểm trên cặp sai CLIP gốc. Nếu trượt thì loại, không chỉnh cường độ. Nguy cơ mất chính thông tin nhận lớp, nhất là khi attention sát đều. Không suy nhân quả từ riêng KL.

Ext-1 phát triển, 14.179 truy vấn đơn RGB và 17.100 photo riêng, không thay KD. 10.000 bootstrap 25 lớp seed 42. Tách bộ chấm, giữ bản trùng. Không mở Ext-2 hay TU.
