# FP có xác nhận nhóm từ mới của patch?

[Từ vào top 32](PATCH_TEXT_MIGRATION_RESULTS.md) và [so kề hạng](INK_WORD_SOURCE_RESULTS.md) gợi ý kiểm tra từng sketch. Ghép hạng Q (33,34), (35,36)… Giữ cặp có đúng một từ vào top 32 của ô. FP thích từ vào là một phiếu thuận. Chọn ô có đuôi nhị thức một phía nhỏ nhất, p=½, hòa lấy ô trước. Dùng làm điểm, các phiếu có thể phụ thuộc. Chấm toàn phân bố với B.

Kế thừa [so kề](https://www.cs.cornell.edu/~tj/publications/joachims_etal_05a.pdf) và [phép dấu](https://ciir-publications.cs.umass.edu/getpdf.php?id=744). Đối chứng đảo phiếu, hoán vị ID phía FP, gần FP, gần Q và đếm từ mới. Kiểm tra [đích](GOAL.md) +5 so P376. Dừng nếu cả chọn có nhãn giữa kết quả và Q cũng thiếu +5 ở một split.
