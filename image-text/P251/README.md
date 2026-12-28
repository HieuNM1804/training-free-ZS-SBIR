# P251 · Chiếu bỏ ba hướng phụ thuộc ngữ cảnh

Đã loại theo ngưỡng +1,5 cho cả hai split. Pilot 40 sketch mỗi lớp, toàn bộ gallery, một từ điển. Dùng 10.000 lần bootstrap ghép theo lớp. Đối chứng và từng can thiệp được chấm riêng. Cấu hình chính là `quotient`.

| Split | Đường đọc | mAP | Δ so với Route | CI 95% |
|---|---|---:|---:|---:|
| 1 | Route | 76.633 | +0.000 | [+0.000, +0.000] |
| 1 | quotient | 76.464 | -0.169 | [-1.081, +0.701] |
| 1 | mean | 76.555 | -0.078 | [-0.721, +0.555] |
| 1 | sham | 76.607 | -0.026 | [-0.756, +0.627] |
| 1 | textonly | 76.338 | -0.295 | [-1.297, +0.642] |
| 1 | additive | 76.580 | -0.053 | [-0.716, +0.594] |
| 2 | Route | 72.941 | +0.000 | [+0.000, +0.000] |
| 2 | quotient | 73.317 | +0.376 | [-0.759, +1.501] |
| 2 | mean | 73.514 | +0.572 | [-0.767, +1.949] |
| 2 | sham | 73.488 | +0.547 | [-1.271, +2.427] |
| 2 | textonly | 73.230 | +0.289 | [-0.950, +1.536] |
| 2 | additive | 73.591 | +0.650 | [-0.693, +2.003] |

Trên Ext-2, mức tăng thấp hơn cả lấy trung bình prompt lẫn tráo hướng. Tương tác quan sát được trên AP chưa đủ để kết luận có thể xóa hình học của prompt.
