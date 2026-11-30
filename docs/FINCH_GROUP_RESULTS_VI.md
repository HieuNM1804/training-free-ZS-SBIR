# FINCH: nhóm không nhãn giúp pilot nhưng mức phân cấp không chuyển ổn định

Adaptation của FINCH CVPR 2019, **novelty thấp và transductive**. Không dùng nhãn hoặc số lớp để tạo partition. Hai miền tạo phân cấp riêng bằng exact cosine nearest neighbors; điểm nhóm là dot giữa semantic trung bình, semantic gốc phá hòa trong nhóm. Không gradient, training hoặc cập nhật CLIP; mọi tính toán trên Kaggle offline hai T4.

| Phương án | Ext-1 mAP | Ext-2 mAP@200 | TU mAP |
|---|---:|---:|---:|
| Semantic, pilot 768 | 74,054 | 74,645 | 72,019 |
| Level 0, chính | 77,898 | 77,323 | 76,083 |
| Level 1 | 79,857 | 76,900 | 75,617 |
| Level 2 | 80,207 | 78,172 | 52,617 |

Mỗi hàng dùng cùng 768 query và toàn gallery. Không ghép level thắng riêng trên từng dataset thành kết quả của một method. Level 0 tăng +3,844/+2,678/+4,064 điểm, nhưng vẫn là prior-art smoothing ở cấp nhóm và chưa chứng minh xử lý được cross-domain.

Số nhóm sketch/photo ở level 2: 61/71, 56/76, 18/79. TU có 2.130 sketch so với 27.262 ảnh; cùng mức phân cấp tạo mức gộp rất khác nhau. BCubed và purity của mọi tầng được lưu sau khi xếp hạng. Đây là bằng chứng cần kiểm tra granularity giữa hai miền, chưa xác định được cơ chế mới để chọn partition không nhãn.

Kiểm chứng tác giả phát hiện khác biệt do explicit-zero CSR: mã công khai gán cạnh thành 0 nhưng SciPy 1.16.3 vẫn coi đó là cạnh khi tìm connected components. Lượt đầu thực sự loại cạnh, nên được giữ riêng ở `threshold-edge-removal-control`. Bản sửa theo hành vi mã công khai khớp cả ba partition của fixture 384 điểm, số nhóm 62/16/5. Không dùng approximate NN/FAISS training. Fixture shared-neighbor component identity khớp; AP và precision của mọi hàng khớp evaluator gốc trong 2e-6; baseline khớp archive trước.

Lượt lỗi cú pháp argsort chưa có kết quả hợp lệ; log vẫn được lưu. Hash nguồn khớp manifest. [Protocol](FINCH_GROUP_PROTOCOL.md) · [Kiểm chứng tác giả](results/finch-groups/remote-snapshot/author-verification.json). Archive SHA-256: `2baa44629ab5526dd601b1f8a0b95544fe585ec201a3bb828144089b009e07f9`.
