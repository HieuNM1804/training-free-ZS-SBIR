# Lệch chung trên fixed-prefix gốc

[Kế hoạch](routing_base-plan.md) · [Mã](../../../experiments/ext1_pair_replay/routing_base.py) · [T4](routing_base.npz) · [Kiểm chứng](../../../experiments/ext1_pair_replay/routing_base_report.py) · [Bảng](routing_base.txt)

17/12/2026, `research/routing-value-projection`, nền `e04f01ef40504c31c564b8cfdf6853175ac83488`, Tesla T4, chỉ Ext‑1. F gốc 69,159. Khớp AP mọi truy vấn, sai số tối đa 3,34 × 10⁻¹⁶. Giữ thứ tự các ảnh đúng, xét từng cặp đúng sai khi loại biên trung bình trên 23 lớp ngoài cặp. Thay đổi proxy của precision gồm phần sửa +5,950 và phần phá −2,676, tổng +3,274 [1,416, 5,083], dương 22/25 lớp. Tỷ lệ ảnh nguồn thắng trong lớp giảm 0,291 điểm phần trăm [−1,192, 0,642]. Bootstrap ghép 25 lớp, 5.000 mẫu, seed 42, gallery và đối chứng cố định. Kết quả dùng nhãn, thay đổi theo từng cặp, không phải mAP hay cận trên. Chưa chứng minh có thể loại hướng này trong một lần đọc ảnh.
