# Tái lập phép đo đề xuất từ 49 patch

[Giao thức](CORETRIEVAL_PROTOCOL.md) · [Báo cáo](CORETRIEVAL_RESULTS.md)

## Thực thi

Phiên Google Colab T4 từ `training-free.ipynb` bắt đầu trống. Dựng lại FP gallery và 49 token sketch từ RGB. Dựng lại cả mốc QG bằng encoder ảnh, encoder từ của cùng checkpoint. Thư mục `ab_src` giữ nguyên cấu hình, cách đọc ảnh và bộ chấm. Script chỉ tiếp nhận ảnh của một sketch trong mỗi lần gọi encoder. Nhân nhiều hàng cùng lúc để xếp hạng, không dùng thống kê giữa sketch. Nhãn dùng cho đánh giá sau khi lưu thứ hạng cùng các hàm băm.

Chạy trong thư mục `patch-research` trên Linux với libseccomp2, CUDA, Python từ 3.11, PyTorch, torchvision, TorchMetrics, NumPy, Pillow, OpenCV và tqdm. Đặt biến môi trường `FP_ROOT` trỏ đến thư mục Sketchy và `FP_CLIP` đến tệp OpenAI ViT-B/32 JIT, cả hai dùng đường dẫn tuyệt đối. Xem [điều kiện dữ liệu](ab_src/gallery.py) và [hàm băm](ab_src/config.json). Các đặc trưng và thứ hạng chiếm khoảng 30 GiB trên đĩa tạm của Colab, chưa tính ảnh và checkpoint. Phiên chạy dùng Python 3.13.18, PyTorch 2.14.1+cu130, torchvision 0.29.1+cu130, TorchMetrics 1.8.2, NumPy 2.4.6, Pillow 13.0.0 và tqdm 4.67.3. Không đưa những mảng này vào Git. Thực nghiệm gốc có một số tác vụ chạy song song. Để giảm nhu cầu bộ nhớ, có thể dùng thứ tự sau.

~~~bash
set -eu
test -d "$FP_ROOT"
test -f "$FP_CLIP"
export FP_ROOT FP_CLIP
export PYTHONPATH="$PWD/ab_src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
code="$PWD/patchstudy"
python -Bu "$code/cr_toy.py"
work=$(mktemp -d)
cd "$work"
pwd
python -Bu "$code/gallery_fp.py" > gallery_fp.log
python -Bu "$code/ce_tokens.py" > ce_cache.log
for job in ce_native ce_language cr_propose cr_ballot cr_qgrank cr_grade cr_classes cr_copies cr_verify cr_minority cr_blank cr_partition
do
    python -Bu "$code/${job}.py" > "${job}.log"
done
~~~

Chạy trong một thư mục kết quả trống. Không tắt assert. Giữ log cho đến khi hoàn tất vì các bước sau kiểm tra hàm băm của bước trước. `cr_qgrank.py` cần log `ce_language.log` kết thúc bằng DONE. Trong đợt này đã dừng phiên bản chờ ban đầu `cr_baseline.py` trước khi nó tạo thứ hạng, vì phép nhập hàm chia gallery bị trùng tên. Phiên bản đã sửa dùng đúng phép chia của `cr_propose.py`. Đã đối chiếu hai nửa 8.550 / 8.550 và 6.276 / 6.276. Khi tính song song, bộ cấp phát CUDA ghi cảnh báo thiếu bộ nhớ tạm ở Ext-2. Chính tiến trình đó tiếp tục và hoàn thành, giữ nguyên lô và dữ liệu.

## Phiên bản thực thi

Nhánh `research/sketch-patch-coretrieval`. Mỗi tác vụ chạy trên Tesla T4 qua notebook, với các tệp có hàm băm ở manifest riêng. Mã gốc của cache từ `abf2620a` được sử dụng nguyên trạng.

| Tác vụ | Commit lưu mã | Phạm vi |
|---|---|---|
| Tạo danh sách | [25a8f189](patchstudy/cr_propose.py) | FP photo, 49 patch và các phép trộn |
| Ghi thứ tự | [4f468da8](patchstudy/cr_ballot.py) | Điểm chính, phiếu thô, FP và tâm chuyển nửa |
| Mốc QG | [de83cafd](patchstudy/cr_qgrank.py) | Hai cách truy hồi ngữ nghĩa |
| Chấm | [de83cafd](patchstudy/cr_grade.py) | AP, precision và ảnh mới |
| Đếm theo lớp | [b7e77afa](patchstudy/cr_classes.py) | Cùng ảnh, khác ảnh và lặp qua hai nửa |
| Đối chiếu | [bf9b1439](patchstudy/cr_verify.py) | Tái dựng thứ tự, chấm KD |
| Kiểm tra bản sao | [bdd02224](patchstudy/cr_copies.py) | Bỏ photo trùng trong danh sách đích |
| Lặp vị trí | [23c6a394](patchstudy/cr_minority.py) | Hậu kiểm sau kết quả Ext-1 |
| Ảnh hằng | [1d54ef59](patchstudy/cr_blank.py) | Hậu kiểm sau cả hai split |
| Phân rã theo vùng trắng | [ec6a44af](patchstudy/cr_partition.py) | Hậu kiểm trên danh sách đã khóa |

## Đọc kết quả

Các tệp `cr_…_1.json` và `cr_…_2.json` là số tổng hợp hai split Sketchy. Các manifest cùng tên không có hậu tố lưu hàm băm mã nguồn tương ứng. Nhánh sử dụng script `ce_*` cũ cho cache và phép trộn. [Kiểm tra nhỏ](patchstudy/cr_toy.py) liệt kê trực tiếp thứ tự phiếu, mọi cặp vị trí và cặp ảnh, AP, số hit, cách chuyển tâm, kể cả hòa. [Kiểm toán tổng hợp](patchstudy/cr_audit.py) chỉ dùng thư viện chuẩn. Chạy `python -Bu patchstudy/cr_audit.py` để kiểm tra bản Git, không cần GPU hoặc dữ liệu. Các kiểm tra trên ảnh thực ở [cr_verify.py](patchstudy/cr_verify.py).

- `cr_propose` lưu đầu vào, dấu kiểm tra hình học và thứ tự top K của từng patch. `ties` đếm danh sách có ít nhất một cặp điểm kề nhau bằng nhau trong K+1 vị trí đầu. Chương trình sắp lại ổn định theo hoán vị đã khóa. [Ext-1](patchstudy/cr_propose_1.json) · [Ext-2](patchstudy/cr_propose_2.json).
- `cr_ballot` lưu hàm băm 9 thứ hạng trên mỗi gallery và hai phép chuyển tâm. Tỷ lệ `shared_frac` áp dụng cho 4 hàng hiệu chỉnh. [Ext-1](patchstudy/cr_ballot_1.json) · [Ext-2](patchstudy/cr_ballot_2.json).
- `cr_qgrank` lưu hàm băm QG và xếp hạng khi bỏ từ chi phối. [Ext-1](patchstudy/cr_qgrank_1.json) · [Ext-2](patchstudy/cr_qgrank_2.json).
- `cr_grade` dùng các khóa `full`, `ab`, `ba`. Khi tách, `ab` xác định nhóm bằng A và chấm B, `ba` đổi chiều. Các hàng `_centers` chuyển tâm nguồn sang đích. Các hàng còn lại tạo bảng đề xuất độc lập ở đích. `all` là mọi sketch, `miss` là nhóm chính, `both` là nhóm QG và FP đều trượt. Thứ tự hàng và cột ở `methods`, `columns`. `signed_counts` đếm sketch có thêm và có mất ảnh đúng, một sketch có thể nằm ở cả hai phía. `hit_sum` là tổng số ảnh thêm và mất. `vs_mix_fp` chứa hai khoảng ghép cặp cho D, lần lượt trừ trộn và trừ FP. [Ext-1](patchstudy/cr_grade_1.json) · [Ext-2](patchstudy/cr_grade_2.json).
- `cr_classes` có các trường cùng cách chọn mẫu. `repeat` đo sự lặp giữa hai nửa trong các nhóm xác định theo toàn gallery. Chỉ dùng trường thứ tư và thứ năm của `lead_fields` để đọc độ lặp khi có hai nửa khác nhau. Trong `full` hai phía trùng nhau. `n_individual` là trung bình số patch cho lớp đúng đứng đầu. `two_individual` là phần trăm sketch có ít nhất hai patch như vậy. [Ext-1](patchstudy/cr_classes_1.json) · [Ext-2](patchstudy/cr_classes_2.json).
- `cr_copies` lưu độ nhạy khi loại kết quả trùng trực tiếp [Ext-1](patchstudy/cr_copies_1.json) · [Ext-2](patchstudy/cr_copies_2.json). `cr_verify` đối chiếu điểm KD và hit [Ext-1](patchstudy/cr_verify_1.json) · [Ext-2](patchstudy/cr_verify_2.json).
- `cr_minority` kiểm tra lặp ở cùng vị trí. Các nhóm `full`, `a`, `b` khác nhau ở cách xác định mẫu. Mỗi nhóm đều đo trên hai nửa. Số `opposed` đếm các sketch mà ít nhất hai vị trí cùng chọn đúng ở hai nửa và một lớp sai được ít nhất bằng số vị trí đó ủng hộ ở cả hai nửa. [Ext-1](patchstudy/cr_minority_1.json) · [Ext-2](patchstudy/cr_minority_2.json).
- `cr_blank` đếm các lớp dẫn đầu sau khi xếp hạng với ba ảnh hằng. Trong `flat_patch_counts` phần tử đầu đếm trường hợp hòa, tiếp theo là số patch cho từng lớp theo `names`. Các tỷ lệ của `white` và `drawn` nằm trên thang 0–1. [Ext-1](patchstudy/cr_blank_1.json) · [Ext-2](patchstudy/cr_blank_2.json).
- `cr_partition` giữ nguyên dự đoán, chia số cặp theo lượng mực. `winning` và `truth` dùng các sketch có số cặp dương cho lớp được xét. Các trường bắt đầu bằng `matched` yêu cầu số cặp dương ở cả ba đối chứng trộn, cùng sketch và cùng lớp. `gap_counts` dùng mọi trường hợp lớp sai dẫn đầu, gồm cả khi số cặp đúng bằng 0. [Ext-1](patchstudy/cr_partition_1.json) · [Ext-2](patchstudy/cr_partition_2.json).
