# Đầu vào và đặc trưng trùng khớp trên cả 31.279 ảnh

18/12/2026 · Sketchy Ext‑1 phát triển · Kaggle Tesla T4. [Kế hoạch lần đầu](role_rgb-plan.md) · [Đối chứng](role_rgb_exact-plan.md) · [Script](../../../experiments/ext1_pair_replay/role_rgb_exact.py) · [Dữ liệu](role_rgb_exact.npz) · [Kiểm chứng](role_rgb_exact.txt)

Từng tệp của 14.179 sketch và 17.100 photo trùng từng byte với ảnh Kaggle tương ứng. RGB, resize bilinear 224 × 224 theo pipeline KD-SBIR của repo và chuẩn hóa với mean, std CLIP. Tất cả pixel nguyên bằng nhau. Dùng đúng đường float32 trên GPU của benchmark, sai số lớn nhất so với cache bằng **0** ở cả CLS và fixed-prefix của cả hai miền. Không xóa ảnh trùng. Không dùng ảnh xám, biên, biến thể ảnh hay kết quả từ nhánh chẩn đoán ảnh cũ để tạo đặc trưng. Hai lần chạy để so số học, không ghép kết quả.

[Lần đầu](../../../experiments/ext1_pair_replay/role_rgb.py) chuẩn hóa CPU vượt ngưỡng 1e−5 ở đúng một CLS photo. Cùng tensor pixel nguyên, đổi nơi chuẩn hóa CPU sang GPU làm sai khác đầu vào tối đa 4,77 × 10⁻⁷. Sai khác so cache ở CLS photo giảm từ 1,57 × 10⁻⁵ xuống 0. Giữ nguyên ngưỡng kiểm tra. Đây là đối chứng số học, không khẳng định hai đường cho cùng thứ tự khi điểm rất sát nhau.

## Quy tắc đầu vào và kiểm chứng cơ chế

Mọi phương án dùng cùng một ảnh RGB theo đúng resize và chuẩn hóa GPU của benchmark. Không chuyển xám, trích biên, tạo thêm góc nhìn hay dùng tín hiệu tiền xử lý để chọn patch. CLIP ViT-B/32 đóng băng. Mỗi đặc trưng được tính độc lập từ một ảnh. Giữ mọi bản trùng trong gallery. Nhãn, ID nguồn và thứ tự toàn gallery chỉ phục vụ chấm và phân tích sau trích xuất.

[Kiểm tra riêng cho R](role_rgb_patch.txt) đã tái tạo đúng từng trọng số attention và vector value của 49 patch, 12 head trên toàn bộ 31.279 ảnh. Các ma trận chiếu và gain cũng khớp checkpoint gốc. [Kế hoạch](role_rgb_patch-plan.md) · [Mã kiểm tra](../../../experiments/ext1_pair_replay/role_rgb_patch.py) · [Tệp kết quả](role_rgb_patch.npz).

Mỗi MVP cần chỉ ra thành phần CLIP can thiệp, dấu hiệu lỗi dự đoán sẽ giảm, đối chứng giữ nguyên RGB và thay đổi duy nhất thành phần đó. Đo riêng lỗi đã sửa và lỗi mới gây ra, mAP và CI theo lớp. Báo tỷ lệ phân biệt ảnh nguồn riêng với kết quả truy hồi theo lớp.

[Tái lập trực tiếp từ RGB](role_rgb_api.md) cho R và z. R khớp từng AP, z có 28 truy vấn khác AP với chênh mAP 1,23 × 10⁻⁸ điểm. [Đối chứng](role_rgb_batch.txt) chỉ thay số hàng khi chiếu qua text tái hiện đúng sai khác. Để chạy role_rgb_batch, cần đặt role_anova_ref.npz vào audit như hướng dẫn cho role_anova.
