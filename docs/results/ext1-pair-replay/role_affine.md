# Tách thành phần của LayerNorm cuối

23/12/2026 · research/last-affine-factors · 4922e206 · 2 T4 · Ext‑1 phát triển · [Kế hoạch](role_affine-plan.md) · [Số liệu](role_affine.txt)

Cùng CLS h, c là h chuẩn hóa theo kênh. Kết quả mAP trên Ext‑1.

| Đầu đọc | h | c | γc | c+β | γc+β |
|---|---:|---:|---:|---:|---:|
| Cosine trước P |40,807|40,819|32,186|41,226|31,998|
| Cosine sau P |40,664|38,927|35,112|33,225|30,161|
| B1 |68,663|68,969|68,408|69,454|68,803|
| W₀ |45,500|52,929|51,224|74,621|74,587|
| Z |28,020|37,076|33,746|75,912|75,101|

γ làm mAP trước P giảm 8,930 nhưng tăng AUC nguồn 1,799 khi lấy trung bình hai thứ tự can thiệp. Bỏ γ trên Z tăng 0,811 [0,384, 1,267], dưới ngưỡng nên loại. Bỏ β đồng thời trên hai miền làm tăng cosine sau P 4,951 điểm và giảm Z 41,355 điểm. Lần đầu ghép lô hai miền trượt kiểm tra vector. Đã bỏ lượt lỗi, tách lô và xác nhận khớp từng vector trước khi chấm lại. Xem [đối chứng](role_lnshift.md).
