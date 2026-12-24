# P127 · Độ nhạy của patch không dự báo đúng mức cải thiện

**Loại H.** Hậu kiểm cùng nguồn, giữ riêng từng truy vấn cho suy luận. C đo độ tập trung, P đo tổng bình phương thành phần vuông góc với vector đầu ra và R đo thành phần song song. Thay NP bằng Qfix cho tương quan giữa ΔP và Δrủi ro chỉ 0,020 [−0,019, 0,063], thấp hơn R 0,036 [0,004, 0,067]. Tương quan ΔP với ΔAP là 0,049 [−0,010, 0,109]. Trong mỗi đầu riêng, P có tương quan âm với AP, −0,253 ở NP và −0,330 ở Qfix. Mối liên hệ này không đủ biện minh việc giảm P khi mã hóa.

Kaggle offline 14.179 sketch, 14.164 đủ bộ ba bản vẽ cùng nguồn, không bỏ ảnh khi chấm. Sai số vector NP và Qfix bằng 0 so P126. Mỗi hệ số Pearson tính sau khi trừ trung bình trong từng nguồn, trung bình đều lớp, CI95 bootstrap ghép 10.000 lần seed 42. Nhánh `research/visual-patch-dispersion` ở `abb8a7cb`, `experiments/visual_patch_dispersion/check.py`. [Công thức và khóa](plan.md) · Tương quan theo lớp (tệp cục bộ) · [Quyết định](decision.json).
