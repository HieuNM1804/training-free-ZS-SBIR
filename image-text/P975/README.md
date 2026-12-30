# P975 · Độ phủ cao có thể đến từ số cơ hội

Trên nhóm P972 có 135 / 104 sketch khó, top 32 DD hơn chọn đều không hoàn lại 23,91 [10,15, 37,79] / 12,93 [4,06, 22,15] điểm phần trăm về tỷ lệ có ít nhất một từ đạt AP ≥50 ở cả hai nửa. Ở top 512, lợi thế chỉ còn 5,18 [−1,98, 12,48] / 2,86 [0,73, 5,98]. So với chấm cùng thứ tự trên các lớp khác, lợi thế ở top 512 là 27,78 / 17,02 điểm. Mỗi lớp có số từ đạt khác nhau. Không diễn giải hai đối chứng như nhau. Đây là hậu kiểm có nhãn, không phải kết quả mAP. Không chọn k theo bảng này.

Bootstrap theo cụm lớp 10.000 lần seed 42. Khớp thứ hạng với P974c. Thời gian chẩn đoán 2,15 / 1,65 giây trên T4. Chạy p975 sau P974c rồi report975.py. [Thiết kế](plan.md) · [Bảng](effects975.csv).
