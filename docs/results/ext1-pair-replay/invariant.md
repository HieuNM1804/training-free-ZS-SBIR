# Đáp ứng đều trên mọi patch có ước lượng được trung bình trên nhiều ảnh?

[Thiết kế và tiền lệ](invariant-plan.md) · [Mã](../../../experiments/ext1_pair_replay/invariant.py) · [Phân tích](../../../experiments/ext1_pair_replay/invariant_report.py) · [Dữ liệu](invariant.npz) · [Thống kê](invariant.txt)

Sketchy Ext‑1 phát triển, Kaggle T4 và CPU cùng phiên cho hệ tuyến tính vì lệnh solve CUDA báo thiếu kernel trên T4. Dùng float64. Sai số cực đại khi kiểm tra điều kiện tích vô hướng, trực giao, trung bình và giá trị mục tiêu 1,55 × 10⁻¹¹. Không đổi evaluator hoặc thứ hạng. Nhánh và nền như kế hoạch.

Điểm gần gốc nhất trên bao affine của các value 49 vị trí cho sai số 0,686 [0,661, 0,710] so với 0,393 khi dùng [ô phẳng](flat_origin.md). Chênh 0,292 [0,270, 0,315]. Loại hướng này. Riêng sai số của trung bình ngoài nguồn là 0,584. Cận dưới lý tưởng khi đã biết đích đạt 0,056 trong metric hiệp phương sai photo và 0,550 theo Euclid. Hai tỷ lệ chia cho hai năng lượng khác nhau và có nghiệm chiếu khác nhau. Không thể bác bỏ mọi cách tạo đáp ứng đều. Phương sai photo chỉ dùng đo sai số. Không dùng nghiệm có nhãn để truy hồi.
