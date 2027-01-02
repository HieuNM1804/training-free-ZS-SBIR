# FP có thể sắp lại từ cho P376?

[Kiểm tra cặp từ](TERM_SPECIFICITY_RESULTS.md) gợi ý FP ưu tiên từ đúng khi Q xếp gần nhau. Thử [tích hạng](https://pmc.ncbi.nlm.nih.gov/articles/PMC4245829/) theo ý tưởng tổng hợp thứ tự như [SIGIR](https://cormack.uwaterloo.ca/cormack/cormacksigir09-rrf.pdf), không giả thiết hai nguồn độc lập. Giữ dãy xác suất Q đã sắp, gán lại theo tích hạng tăng dần của Q và FP trên từ vựng. Phá hòa theo chỉ số từ. Photo giữ nguyên.

So với chỉ dùng hạng FP, hoán vị tên phía FP seed 42, tổng logit, và chỉ xếp lại hạng 33–512 của Q. Cần hơn P376 và hoán vị trên hai split. Dừng nếu chọn hoàn hảo giữa hai kết quả vẫn dưới +5. [Quy trình](README.md).
