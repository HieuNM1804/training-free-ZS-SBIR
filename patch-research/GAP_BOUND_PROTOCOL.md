# Sửa hoàn hảo những cặp sát điểm có đủ không?

[Patch chọn từ](PATCH_CONDITIONING_RESULTS.md) phân biệt một số cặp có chênh log điểm ≤0,01. Giữ thứ tự mọi cặp cách xa hơn, kể cả ngoài top 200. Đo cận trên dùng nhãn cho P376 gốc và bốn bản.

Xếp ảnh đúng lên sớm nhất có thể. Ext-2 cho phép số ảnh đúng trong top 200 thay đổi, dùng [cận tiền tố](patchstudy/proposal_bounds.py). Kiểm tra thêm tỷ số điểm 1,1 đến 16. So với mốc P376 gốc cộng 5. Đây là chẩn đoán, không dùng chọn tham số.
