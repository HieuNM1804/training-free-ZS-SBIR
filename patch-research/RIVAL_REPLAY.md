# Tái lập thí nghiệm patch và ảnh cạnh tranh

[Kết quả và quyết định](RIVAL_RESULTS.md) · [Giả thuyết và đối chứng](RIVAL_PROTOCOL.md)

## Phạm vi kiểm chứng

Các tác vụ đã chạy trên Tesla T4 qua phiên Colab của `training-free.ipynb`. Sử dụng cùng các file ảnh và biểu diễn FP, CLS, từ của những lần chạy trước đã đối chiếu hàm băm. Tái tính thao tác bỏ từng key/value từ RGB cho toàn bộ sketch. Ghi thứ tự và quyết định trước khi đánh giá. Chỉ mã nguồn, cấu hình, mã kiểm tra và số liệu tổng hợp được lưu trên Git. Không cần notebook để chạy lại các tập lệnh.

* [Kiểm tra can thiệp](patchstudy/ce_retract.py) so với attention gọi trực tiếp ở một số vị trí và so với biểu diễn gốc trên toàn bộ 26.873 sketch. Sai lệch lớn nhất lần lượt dưới 1,2 × 10⁻⁷ và 2,4 × 10⁻⁷.
* [Chấm lại bằng KD-SBIR](patchstudy/ce_rivalkd.py) dựng lại các hoán vị bằng NumPy, kiểm tra mỗi hoán vị có đủ photo, gán điểm đơn điệu cho thứ tự đã cố định rồi tính lại AP và precision qua TorchMetrics. Sai lệch AP tối đa dưới 0,000031 điểm trên toàn bộ sketch. Phép kiểm chứng này không mã hóa lại RGB. [Ext-1](patchstudy/ce_rivalkd_1.json) · [Ext-2](patchstudy/ce_rivalkd_2.json).
* [Kiểm tra phép chuyển nửa](patchstudy/ce_source.py) tính lại các lựa chọn trên vector thật, so sánh từng hàng theo cả hai chiều. Khi chấm độc lập trên CPU với tích vô hướng tính lại theo lô nhỏ hơn, chênh AP tối đa 0,01401 điểm ở Ext-2. [Kiểm toán số học](patchstudy/ce_precision.py) trên 800 và 700 thứ hạng mẫu, mỗi thứ hạng chỉ tính một lần dù hai chiều dùng lại cùng ảnh. Chỉ 1 trong 700 ở Ext-2 có thay đổi AP lớn hơn 0,00001 do thay kích thước lô nhân ma trận. Chênh cosine tối đa dưới 0,000001. Dùng đúng ma trận điểm, chênh AP giữa CPU và GPU dưới 0,000015 cho cả hai split. [Ext-1](patchstudy/ce_precision_1.json) · [Ext-2](patchstudy/ce_precision_2.json).
* [Bài kiểm tra nhỏ](patchstudy/ce_toy.py) dùng vòng lặp Python để dựng cặp, mặt nạ, thứ hạng, AP và đếm cặp độc lập trên 3.888 trường hợp, gồm cả hòa điểm và không có cặp. Duyệt hết cách chọn m trong C cho 1.154 tổ hợp số lượng với C từ 1 tới 8, kiểm tra kỳ vọng và giới hạn hit.
* [Kiểm tra tổng hợp](patchstudy/ce_audit.py) đối chiếu các bảng JSON, đối chứng ghép cặp, mức thay đổi AP và precision, số lượng truy vấn và các hàm băm mã nguồn. Dùng văn bản UTF-8 với xuống dòng LF như khi gửi đến Colab. Chạy từ thư mục `patch-research` bằng `python -Bu patchstudy/ce_audit.py` chỉ cần thư viện chuẩn. Không chạy Python với tùy chọn bỏ câu lệnh assert.
* [Hàm băm của 28 báo cáo](patchstudy/ce_run_hashes.json) từ 14 tác vụ trong đợt nghiên cứu này, đối chiếu với log hoàn thành trên T4. JSON trên Git được thụt dòng cho dễ đọc. Chương trình kiểm tra đưa về cách ghi một dòng ban đầu bằng `json.dumps` trước khi đối chiếu. Các tệp trung gian chứa thứ hạng và đặc trưng chỉ lưu trong phiên tính toán.

## Môi trường và dữ liệu

Phiên thực nghiệm dùng Linux với libseccomp2, Python 3.13.18, PyTorch 2.14.1+cu130, torchvision 0.29.1+cu130, TorchMetrics 1.8.2, NumPy 2.4.6, Pillow 13.0.0, tqdm 4.67.3 và OpenCV. Chạy một tiến trình chấm mỗi lần là đủ. Mỗi hàng của lô tương ứng một sketch, không tính thống kê chéo giữa sketch để suy luận. Seed tách photo và bootstrap là 42. Các đối chứng trộn dùng 42, 43, 44.

Đặt `FP_ROOT` tới Sketchy, `FP_CLIP` tới checkpoint OpenAI ViT-B/32 dạng JIT. Cấu trúc và thứ tự tệp được kiểm tra bởi [gallery.py](ab_src/gallery.py), [common.py](ab_src/common.py) và [config.json](ab_src/config.json). Dữ liệu Sketchy và checkpoint phải có sẵn trong máy chạy. Dùng các đường dẫn tuyệt đối. Mỗi lần chạy dùng một thư mục trống để tránh dùng lại tệp của lần chạy dở dang.

~~~bash
set -eu
test -d "$FP_ROOT"
test -f "$FP_CLIP"
export FP_ROOT FP_CLIP
export PYTHONPATH="$PWD/ab_src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
code="$PWD/patchstudy"
python -Bu "$code/ce_toy.py"
work=$(mktemp -d)
cd "$work"
pwd
python -Bu "$code/gallery_fp.py" > gallery_fp.log
python -Bu "$code/ce_tokens.py" > ce_cache.log
for job in native language base support agreement minimal constrained \
           rivals retract decision rivaleval rivalkd locality budget pairauc \
           transfer source precision reference directmean purity
do
    python -Bu "$code/ce_${job}.py" > "ce_${job}.log"
done
~~~

Giữ các tệp log đến hết quy trình. Các chương trình sau đọc hàm băm được in bởi chương trình trước. Trong thư mục kết quả mới, mỗi tệp `ce_…_1.json` chứa kết quả Ext-1 và `ce_…_2.json` chứa Ext-2. Tên `ab` nghĩa là chọn trên A rồi chấm B, `ba` là chiều ngược lại. Tại `ce_rivaleval`, cột AP theo thứ tự `rules`, hàng `held` tính trên giá trị trung bình hai chiều của từng sketch. Số cặp trong `held` cũng là trung bình. Hai mục `ab` và `ba` có số cặp nguyên của từng chiều. Hàm băm `sha` trong một báo cáo là của mảng trung gian phục vụ đối chiếu giữa các bước của lần chạy đó.
