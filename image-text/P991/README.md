# P991 · Đổi hình học của từ trước softmax

Bác giải thích chỉ do phép chiếu. Dùng SVD của ma trận từ đã trừ tâm B = UΣVᵀ, thay B bằng √(tr(BᵀB)/512) UVᵀ. Giữ nguyên β=90. Phép thay giữ tổng bình phương chuẩn và không giữ từng chuẩn. Hai mốc KD trên mẫu 1.000 / 840 sketch là 54,562 / 58,861 với cosine N49/F49 và 76,238 / 74,810 với P376. Đối chứng cho 12,423 / 11,760, chênh −63,815 [−68,926, −58,611] / −63,049 [−69,865, −55,647]. Trên nhóm đảo tăng chọn ở nửa kia, phần đóng góp hình học trung bình sáu thứ tự có CI chứa 0. Kiểm tra số học không quá 3,44e−15, độ lệch với AP P961 tối đa 2,39e−7. Đây là đối chứng độ nhạy. Chưa tách tác dụng của độ dài từng từ và quan hệ giữa từ.

T4 54,39 / 35,17 giây. Bootstrap theo lớp 10.000 lượt seed 42. Chạy p991 sau P989 rồi report991.py. [Kế hoạch](plan.md) · [Số](effects991.csv).
