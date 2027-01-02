# FP có phân biệt đúng khi P376 cùng ưu tiên một photo?

Mượn thiết kế 2×2 của [Winoground, CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/papers/Thrush_Winoground_Probing_Vision_and_Language_Models_for_Visio-Linguistic_Compositionality_CVPR_2022_paper.pdf). Khóa điểm từng cặp độc lập. Chỉ evaluator ghép hai sketch khác lớp với cùng hai photo tương ứng.

P376 bốn bản ưu tiên cùng ảnh trong top 200, tỷ số 1,25–2 hoặc ≥2, lệch log ≤0,01. Seed 42, thử 128 cặp mỗi sketch mỗi khoảng, giữ một cặp khớp. Đo tỷ lệ sửa, giữ, trung bình hai tỷ lệ và dấu tổng chênh đúng trừ sai. Tổng khử độ ưu tiên cố định theo ảnh.

Chỉ phát triển tín hiệu FP nếu cả trung bình và dấu tổng có cận dưới 95% trên 50 ở hai split. Báo riêng nhóm trắng và kiểm tra lệch dấu P376.
