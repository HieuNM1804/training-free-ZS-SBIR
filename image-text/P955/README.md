# P955 · Vùng khác thường có giúp phân biệt hai từ sát điểm?

**Loại.** Sau khi chiếu bỏ các biến đã định, phần dư của bản đồ conv1 trong sketch dự báo đúng hướng thay đổi AP ở 52,44% [45,50, 58,94] / 51,51% [44,50, 57,21]. Chênh với tráo vị trí +3,95 [−3,59, 12,07] / +6,10 [−5,30, 15,21] điểm phần trăm. Không đủ chứng cứ phân biệt 50% hoặc vượt đối chứng. Kết luận giới hạn ở phép chiếu tuyến tính và các cặp sát điểm. Câu hỏi còn mở là vị trí ở P954 chủ yếu nhận ra nguồn nhờ tư thế hay thực sự đóng góp cho AP lớp.

11.175 / 9.686 cặp, 1.000 / 840 sketch. Trọng số |ΔAP| của P947b, bootstrap cụm lớp ghép 10.000 lượt seed 42. Tỷ lệ không phải mAP. Chạy transfer.py abd630 p955 launch sau P952b, fetch.py p955 rồi report955.py. Xác nhận từ trùng P947b, sai số trực giao dưới 1,6e−15. Thời gian 3,05 / 2,78 giây từ cache trên T4. [Thiết kế](plan.md) · [Bảng](effects955.csv).
