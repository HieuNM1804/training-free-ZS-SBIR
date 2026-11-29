# FreeCP một phần cho SBIR: novelty thấp, kết quả âm

Không chọn cơ chế này làm method chính. Đây chỉ là bản thích nghi bước sàng lọc dư thừa của [FreeCP](https://arxiv.org/abs/2508.00557), không phải toàn bộ phương pháp. Không sử dụng LLM, mô tả chi tiết, bounding mask theo contour, gradient hay training.

Pilot chạy Kaggle offline hai T4, FP32, CLIP ViT-B/32 đóng băng. Mỗi split có 768 sketch seed 42 và toàn bộ gallery. Semantic Dot đạt 76,4591/71,6336 mAP trên chính mẫu này.

| Đối chứng | Ext-1 delta mAP | Ext-2 delta mAP |
|---|---:|---:|
| Sàng lọc không gian, ngưỡng 0,01 | -1,157 | -1,402 |
| Giữ cùng số từ theo logit | -0,056 | +0,078 |
| Tráo affinity, ngưỡng 0,01 | -1,853 | -2,857 |
| Sàng lọc không gian, ngưỡng 0,03 | -2,656 | -4,713 |
| Sàng lọc không gian, ngưỡng 0,1 | -6,911 | -8,227 |

Ngưỡng nhẹ nhất giữ trung bình khoảng 31 từ mỗi view, không cần fallback. Ở ngưỡng 0,1, một số view không giữ từ nào và dùng posterior native; tỷ lệ được ghi trong JSON. Không coi fallback là bằng chứng chọn khái niệm thành công.

Affinity đúng tốt hơn affinity tráo ở ngưỡng nhẹ, nhưng vẫn kém logit semantic với cùng số từ. Kết quả không hỗ trợ phát triển tiếp cơ chế này trong cấu hình đã đo. Việc bỏ các thành phần của FreeCP là khác biệt quan trọng; không diễn giải đây là bác bỏ toàn bộ paper.

Đã kiểm tra 20 hàng AP/precision/delta từ tensor từng truy vấn, SHA-256 nguồn và dữ liệu. Native forward khớp dưới 1e-5; tham số trước/sau inference có cùng hash, không gradient. Không chấm TU-Berlin. [Protocol](FREECP_PARTIAL_PROTOCOL.md) · [Kiểm chứng](results/freecp-redundancy-sbir/remote-snapshot/verification.json).

Archive SHA-256: `f8bd14a25aeda04c64b1e68c125fffe28549c5cb86bf58e7850770af99df22c1`. Mục tiêu contribution mới tăng 4–5 mAP vẫn chưa đạt.
