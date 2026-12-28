# P260 · Attention giữa vùng rời

P82 cho thấy dịch pixel cắt nét nên không thể quy lỗi cho grid. P236 có nhiều lỗi không tìm được tên đúng dù đổi đầu đọc. Kiểm tra giả thuyết chia nét từ patchify. Đặt stride 16 của conv gốc 32 chỉ ở sketch trước các block, 13×13 không padding, nguyên RGB. Mỗi cấu hình suy luận một ảnh, một lưới duy nhất, một CLS. Mặt nạ attention cho phép tự đọc và đọc mọi patch có vùng pixel rời. Trọng số nền của self và CLS cùng bằng số ô rời chia 48 để bảo toàn tỷ lệ 1:1:48 nếu logit bằng nhau. Đối chứng chia pha của SeeFine (Kubaty và cộng sự, arXiv 2611.41047, mục 2, phương trình 3) dùng cùng stride không padding. So thêm full, bỏ cân self và nội suy từ 49 token. Không tuyên bố mới cho stride hoặc đổi khối lượng attention. Bác nếu dưới +1,5 hoặc CI lớp không dương hoặc không vượt SeeFine và nội suy. Giữ cùng text, β90, photo, nhóm 40/lớp đã khóa. Không điều chỉnh stride theo kết quả.

| Split | Phép đọc | mAP | Chênh | CI 95% |
|---|---|---:|---:|---:|
| 1 | CLIP | 30.605 | -46.028 | [-51.417, -40.719] |
| 1 | Route | 76.633 | +0.000 | [+0.000, +0.000] |
| 1 | disjoint | 72.174 | -4.459 | [-6.640, -2.306] |
| 1 | phase | 77.087 | +0.454 | [-0.774, +1.637] |
| 1 | full | 70.885 | -5.748 | [-9.273, -2.416] |
| 1 | unit | 72.111 | -4.522 | [-6.972, -2.134] |
| 1 | interpolated | 68.425 | -8.208 | [-12.131, -4.691] |
| 2 | CLIP | 34.949 | -37.993 | [-45.968, -29.284] |
| 2 | Route | 72.941 | +0.000 | [+0.000, +0.000] |
| 2 | disjoint | 70.514 | -2.428 | [-4.996, +0.191] |
| 2 | phase | 74.459 | +1.518 | [-0.358, +3.445] |
| 2 | full | 68.870 | -4.072 | [-7.780, -0.403] |
| 2 | unit | 68.668 | -4.274 | [-7.048, -1.760] |
| 2 | interpolated | 68.439 | -4.503 | [-8.896, +0.083] |

Ext-1 dùng AP toàn gallery. Ext-2 dùng AP@200. Tất cả photo giữ trùng. Bootstrap 10.000 lần ghép theo lớp. Không phải đánh giá độc lập.
So với Route trên đúng 40 truy vấn mỗi lớp. Loại theo ngưỡng hiệu ứng hoặc CI.
