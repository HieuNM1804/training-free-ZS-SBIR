# P1100 | Lặp tên trong câu hai danh từ

Khi cố định A hoặc B ở vế sau, CLIP chọn từ kia trong cả hai chiều ở 85,84% / 87,66% cặp đầu. Thay ảnh bằng hướng tổng hai vector chữ cũng đạt 86,80% / 87,76%. Hiệu mức đảo chiều ròng giữa đầu và cuối danh sách sau khi trừ hiệu ở đối chứng chữ là +7,08 [3,90, 10,19] / +7,51 [5,14, 9,85] điểm phần trăm. Tín hiệu này đối xứng nên chưa chọn được từ nào đúng.

Hậu kiểm có nhãn, không phải mAP. Bootstrap lớp 10.000 lượt seed 42. Xem plan.md và summary.csv. Tái lập qua collect.py với cache P1066 và P1078 trong research.ipynb, sau đó audit.py --v114 <V114/full1>. P1101 cần thêm P1100.
