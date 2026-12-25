# P179 · Khi bản vẽ khác cùng nguồn sửa một lỗi sâu, tín hiệu lớp đúng phục hồi nhiều nhất

Ở FP, trong những cặp sai có ảnh đúng sau hạng 1.000 rồi đổi dấu nghiêm ngặt khi thay sketch bằng một bản vẽ cùng ảnh nguồn, phần phục hồi biên do lớp đúng là 61,53% [52,83, 68,99]. Phần giảm ở lớp sai là 20,83% [16,45, 25,96]. Hiệu ứng riêng của hai ID là 17,64% [14,11, 22,06]. Trên 84,13% trọng số sửa, lớp đúng tăng ở cả hai nửa gallery khi loại chính hai ID đang xét khỏi trung bình lớp. H1–H4 đạt theo từng CI95 ghép 25 lớp. Chưa kiểm soát ảnh hưởng của việc chọn các cặp đã đảo dấu. Cần đối chiếu với cặp không chọn theo kết quả bản vẽ thứ hai trước khi quy cho một cơ chế trong CLIP.

|Đọc|Trọng số lỗi sâu đổi dấu (%)|Lớp đúng U (%)|Lớp sai V (%)|Riêng hai ID L (%)|
|---|---:|---:|---:|---:|
|CLIP|32,15|64,73|10,05|25,22|
|NP|59,59|59,92|18,79|21,29|
|FP|65,33|61,53|20,83|17,64|
|Psham|65,24|61,07|22,59|16,33|

Mỗi hàng chọn lỗi riêng. U, V, L có dấu và cộng thành 100%. Tính trên cả bảng, U của FP là 56,32% [47,84, 64,20]. Cột đổi dấu giữ nguồn đơn ở mẫu số, khác P167 bỏ lượt thiếu. Tử số và tổng trọng số từng lớp từng seed khớp P167. Không thể dùng sketch thứ hai khi truy hồi. Đây là phân tích sau chấm, không phải mức tăng mAP. Đổi bản vẽ có thể thay nội dung và phong cách. [StyleMeUp](https://openaccess.thecvf.com/content/CVPR2021/papers/Sain_StyleMeUp_Towards_Style-Agnostic_Sketch-Based_Image_Retrieval_CVPR_2021_paper.pdf) đã nghiên cứu độ nhạy theo bản vẽ.

Ext‑1 phát triển. Từ P166 trên Kaggle offline chạy audit.py trong thư mục image với PYTHONPATH trỏ vào đó, sau đó check.py từ workspace với tổng theo lớp của P167. Tái lập AP tối đa lệch 1,96e−7. [Khóa](plan.md) · [Số liệu](decision.json) · [Kiểm tra](source.json).
