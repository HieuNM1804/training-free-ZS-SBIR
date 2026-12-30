# P1056 · Truy hồi sketch → photo bằng CLS của DINO

Đã chấm toàn bộ hai split trên Kaggle với 2 T4. Ext‑1 gồm 14.179 sketch và 17.100 photo thuộc 25 lớp. Ext‑2 gồm 12.694 sketch và 12.552 photo thuộc 21 lớp. Hai split dùng cho phát triển. Giữ mọi ảnh trùng. Không chấm TU.

|Mô hình|Ext‑1 mAP@all|P@100|Ext‑2 mAP@200|P@200|
|---|---:|---:|---:|---:|
|CLIP ViT-B/32|30,16|41,41|36,18|33,66|
|DINO ViT-S/16|9,36|5,65|10,97|7,65|
|DINO ViT-B/16|10,10|6,50|11,71|8,52|
|DINOv2 ViT-S/14|29,79|29,93|22,54|21,57|
|DINOv2 ViT-B/14|51,89|56,44|43,80|43,20|

**DINOv2-B/14** hơn CLIP gốc 21,72 điểm [15,45 đến 28,47] trên Ext‑1 và 7,62 [0,33 đến 14,36] trên Ext‑2. Hiệu tính trước khi làm tròn. Bootstrap ghép cặp theo lớp 10.000 lượt, seed 42, giữ trọng số theo số truy vấn. Số lớp thắng là 24/25 và 14/21. Trên Ext‑2, `windmill` tăng 32,72 điểm trong khi `raccoon` giảm 27,73. Không thể tách ảnh hưởng của cách tiền huấn luyện, tập ảnh và kích thước patch từ so sánh này.

## Giao thức

Dùng [DINO](https://github.com/facebookresearch/dino) và [DINOv2](https://github.com/facebookresearch/dinov2) với trọng số Meta tải trực tiếp trên Kaggle. Không dùng register token hay đầu phân loại. Một ảnh RGB resize thẳng về 224×224 bilinear như V114, chuẩn hóa ImageNet cho DINO và chuẩn hóa CLIP cho CLIP. Cố định forward gốc, FP32, một sketch mỗi lượt. Lấy CLS sau chuẩn hóa cuối của DINO, đầu ra thị giác gốc của CLIP. Chuẩn hóa L2 rồi so cosine trong từng mô hình. Không dùng text, augmentation, rerank hay thống kê gallery.

[Điểm](scores.csv) · [Kết quả từng lớp](classes.csv) · [Hiệu và CI95](differences.csv) · [Kiểm tra](checks.csv) · [Đồng điểm](ties.csv)

CLIP khớp cả bốn metric V114 ở từng truy vấn. 45 kiểm tra mỗi split có sai số điểm bằng 0. Khi đảo gallery trên Ext‑2, DINOv2-B/14 đổi hai vị trí đồng điểm ngoài top 200, không đổi bốn metric. Mỗi ZIP chứa kết quả từng truy vấn và bằng chứng. `dn1056a.tgz` là gói gửi ban đầu. Thư mục `image` bổ sung `path_pairs.py` dùng trong import của evaluator trước khi chấm.

## Tái lập

Dùng thư mục `image` trong Git. Trên Kaggle với hai dataset Sketchy và CLIP như V114, chạy `download.py` trong `/kaggle/working/dino1056/models` và đối chiếu [SHA256](download.log). Dùng [mã DINO gốc](https://github.com/facebookresearch/dino/blob/main/vision_transformer.py) với SHA256 `b1f998d5f49ab43666b9fc6d007c5f6540c3ead2e8645e144f74045f63ff44d7` dưới tên `dino_v1.py`. Đổi import `trunc_normal_` từ `utils` sang `torch.nn.init` cho bước khởi tạo trước khi nạp đầy đủ trọng số. Giải nén [mã DINOv2](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/e8a01b58/docs/results/independent-encoder/official-source.zip) vào cùng thư mục. Từ thư mục chứa `image`, chạy `CUDA_VISIBLE_DEVICES=0 python -Bu image/run.py 1` và `CUDA_VISIBLE_DEVICES=1 python -Bu image/run.py 2`.

Để đối chiếu hai ZIP đã lưu, đặt P1056 trong `ket-qua/anh-anh/` cạnh [V114/full1](https://github.com/HieuNM1804/training-free-ZS-SBIR-visual2-evidence/tree/d7fca4a/ket-qua/visual-2/V114/full1) với `results.zip` đã giải nén và chạy `python -B report.py`. `progress.json` là bản ghi giữa lượt chạy, điểm cuối trong `scores.csv`.
