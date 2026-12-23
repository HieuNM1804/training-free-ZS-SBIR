# Dấu âm không giải thích phần lớn lựa chọn nguồn bị mất

[Kế hoạch](mass_sign-plan.md) · [Mã](../../../experiments/ext1_pair_replay/mass_sign.py) · [Dữ liệu](mass_sign.npz) · [CPU](../../../experiments/ext1_pair_replay/mass_sign_report.py) · [Kết quả](mass_sign.txt)

17/12/2026. Chỉ Sketchy Ext‑1 phát triển, `research/conditional-patch-moment` nền `e04f01ef40504c31c564b8cfdf6853175ac83488`, Tesla T4. Tách phản ứng của từng vị trí trước khi bình phương trong moment thô. Hai phần cộng lại khớp điểm gốc tới 1,55 × 10⁻⁶. Mọi hạng lấy từ đủ 17.100 ảnh. 5.000 bootstrap theo 25 lớp, seed 42.

Chỉ giữ phản ứng dương cho 70,801 mAP, chênh −0,001 [−0,013, 0,010] so moment thô. Trong các lỗi chọn nguồn mới do bước [đưa phương sai vào](mass_path.md), đối chứng này sửa 3,17% và phá 2,55% trong nhóm vừa được sửa. Tỷ lệ chọn nguồn phục hồi 0,038 [0,013, 0,063] trên mức giảm 0,467 điểm phần trăm. Tỷ lệ ghép theo thứ hạng phục hồi 0,088 [0,033, 0,150] trên mức giảm 0,468. Cả hai đều trượt yêu cầu phục hồi một nửa. Kết luận chỉ áp dụng cho moment trước căn theo tọa độ.
