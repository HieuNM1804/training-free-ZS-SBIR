# Quan hệ phân cấp WordNet chỉ giải thích một phần nhỏ các từ được chọn

Chẩn đoán trên toàn bộ 14.179/12.694 cặp Sketchy và ảnh nguồn. Không thay retrieval, không báo cáo mAP. Danh từ được CLIP chọn từ bank601 hoặc bank20.558 từ; không dùng tên lớp để chọn từ hoặc nghĩa. Nhãn chỉ tạo đối chứng cùng/khác lớp. Tất cả chạy Kaggle offline, không gradient/training.

| Từ điển, nghĩa đầu tiên, nguồn thật | Ext-1 | Ext-2 |
|---|---:|---:|
| 601: ánh xạ được cả hai từ | 88,69% | 87,21% |
| 601: sketch là hypernym của photo | 1,40% | 3,21% |
| 601: photo là hypernym của sketch | 1,09% | 2,36% |
| 20.558: ánh xạ được cả hai từ | 35,12% | 33,90% |
| 20.558: sketch là hypernym của photo | 1,42% | 2,53% |
| 20.558: photo là hypernym của sketch | 1,43% | 0,72% |

Mẫu số của các hàng là toàn bộ cặp, không chỉ cặp ánh xạ thành công. Với mọi nghĩa WordNet, chiều sketch-hypernym trong bank601 tăng lên2,12%/4,06%, nhưng ảnh khác nguồn cùng lớp đạt2,20%/4,72%. Tín hiệu có liên quan lớp song chưa đặc hiệu cho nguồn thật. Không được diễn giải phần không ánh xạ thành không có quan hệ ngữ nghĩa.

Đúng cùng từ xuất hiện ở40,66%/34,24% cặp nguồn với bank601, giảm còn11,40%/7,90% khi mở rộng dictionary. Sự giảm này chưa tự chứng minh các từ khác nhau mô tả những mức trừu tượng của cùng concept. Bằng chứng hiện tại chưa đủ để chọn quan hệ hypernym làm nguyên lý chính cho method mới.

Đã kiểm tra chiều quan hệ bằng ví dụ công khai, đối xứng khi đảo hai từ, và toàn bộ tên ảnh nguồn/đối chứng. Một thuật toán tổ tiên độc lập dùng hypernym_paths khớp trên4.132 synset. Tần suất báo cáo được tính lại từ mã quan hệ từng cặp; hash nguồn và WordNet khớp. Archive chứa word IDs, per-pair codes và metadata.

[Protocol](TAXONOMIC_ABSTRACTION_PROTOCOL.md) · [Verification](results/taxonomic-abstraction/remote-snapshot/verification.json). SHA-256 archive: `999d63e3d2c5f68c7055b81686c0c4cd6217e6eb9da127c3479e9aabffd3bdb0`.
