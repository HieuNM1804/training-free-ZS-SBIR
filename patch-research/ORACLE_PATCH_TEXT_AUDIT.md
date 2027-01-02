# Kiểm tra patch qua text

[Đổi mốc chọn ảnh–ảnh](ORACLE_PATCH_TEXT_CHECK.md) sang @all, chấm text Ext-2 @200 đạt 81,19 thay vì 77,32. Chênh +3,88 [−0,46, 12,10]. Trên 3.332 sketch hòa tăng 14,57. Trên 9.362 sketch còn lại tăng 0,07. Chia đều các ô hòa đạt 77,98. [Mã](patchstudy/oracle_text_cutoff.py) · [Ext-1](patchstudy/oracle_text_cutoff_1.json) · [Ext-2](patchstudy/oracle_text_cutoff_2.json).

A100, research.ipynb, seed 42. Chạy [mã hóa photo](patchstudy/gallery_fp.py), [sketch](patchstudy/ce_tokens.py), [từ](patchstudy/ce_language.py), [điểm](patchstudy/oracle_text_scores.py), [chấm](patchstudy/oracle_text_report.py), [so ID](patchstudy/oracle_text_ids.py), [xuất bảng](patchstudy/oracle_text_summary.py). [Đầu vào 1](patchstudy/oracle_text_scores_1.json) · [2](patchstudy/oracle_text_scores_2.json).

KD-SBIR chấm lại bảy hàng trên toàn bộ sketch và 512 sketch mỗi chiều tách gallery, sai số dưới 0,000023 điểm. Tái dựng từ pixel trên tám cặp mỗi split, lệch dưới 0,000015. [Kết quả](ORACLE_PATCH_TEXT_RESULTS.md).
