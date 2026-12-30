# P984 · Đổi vị trí hay đổi trọng số trong AP?

Ở lớp sai được P977 chọn, phân rã phần mất tăng trên mỗi hit thành thay đổi số ảnh sai đứng trước, trọng số của hit và phần ra vào cutoff. Với hit xuất hiện cả hai lần, Δ(nw) = Δn × trung bình w + Δw × trung bình n. Phần tăng 3,164 / 5,059 điểm gồm hiệu ứng số ảnh sai −56,20% / +98,99%, hiệu ứng trọng số +156,20% / −48,24% và phần ra vào 0 / +49,25%. Các tỷ lệ có dấu do triệt tiêu. Không qua ngưỡng 50% ở Ext‑1. Trên toàn bộ các cặp đúng sai, tỷ lệ đảo của lớp cạnh tranh giảm trung bình 0,416 / 0,525 điểm phần trăm. Không suy ra text làm tăng lỗi một cách phổ quát. Tỷ lệ lặp 94,97 / 96,00% ở kiểm tra qua hai nửa dùng đối thủ được chọn từ một nửa, nên chỉ xem như hậu kiểm có nguy cơ thiên lệch.

Chấm P984 trên Kaggle sau P977 và P980b. T4 48,87 / 21,51 giây, sai số phân rã dưới 5e-15 trước lưu float32. Bootstrap cụm lớp ghép 10.000 lần seed 42. [Thiết kế](plan.md) · [Số](effects984.csv) · [Phân tích](report984.py).
