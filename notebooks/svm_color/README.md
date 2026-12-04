# `svm_color.ipynb`: SVM trên histogram màu HSV

Phân loại 4 mức độ chín chỉ dựa vào **màu vỏ chuối**.

```
ảnh 224×224 + mask Otsu ──► HSV ──► histogram 3D 1728 chiều ──► StandardScaler ──► SVM tuyến tính ──► nhãn
```

## Chạy

**Kaggle**

1. Đã chạy notebook `preprocessing` (output có `manifest.csv`, `images/`, `masks/`).
2. Tạo notebook mới, **File → Import Notebook** → chọn `svm_color.ipynb`.
3. **Settings → Internet = On** (cell đầu clone code `src/` từ GitHub, nhánh `main`). CPU là đủ: SVM của
   scikit-learn không dùng GPU.
4. **Add Input** = output của notebook `preprocessing`; kiểm tra `DATA_DIR` ở mục 1.
5. **Run All**, xong thì **Save Version** để giữ `results.csv`.

**Máy local** (dự phòng khi Kaggle chậm): đặt data ở `outputs/kaggle_preprocessing/banana_preprocessed` (hoặc đặt
biến môi trường `BANANA_DATA_DIR`), mở notebook từ thư mục `notebooks/svm_color/`. Kết quả ở `outputs/svm_color/`; đặc trưng
cache ở `outputs/features/` và dùng chung cho cả 4 notebook SVM.

## Đặc trưng

### Histogram 3D HSV (`hsv_hist`, 1728 chiều)

Ảnh đổi sang HSV (`cv2.COLOR_RGB2HSV_FULL`): **H** (sắc độ: màu gì), **S** (độ bão hoà: rực hay nhạt), **V** (độ sáng),
cả 3 kênh 0..255. Khác RGB, màu và độ sáng nằm ở các kênh riêng, nên cùng một quả chụp sáng hay tối có H gần như
không đổi. Mỗi kênh chia 12 khoảng (bin H rộng 30°), đếm pixel theo **tổ hợp** (h, s, v) → 12³ = 1728 ô, tổng = 1.
Nhờ đếm theo tổ hợp, vàng sáng (vỏ chín) khác vàng tối (đốm nâu). Chuối xanh → vàng → nâu nên độ chín đọc gần như
trực tiếp từ H. Với mask, chỉ đếm pixel vỏ chuối.

## Huấn luyện

Giống nhau ở cả 4 notebook SVM, xem mục *Nhánh SVM* trong [`README.md`](../../README.md) gốc: SVM tuyến tính
(`LinearSVC`, hinge loss), `GridSearchCV` chọn `C ∈ {0.0001, 0.001, 0.01, 0.1, 1}` trên 5 fold theo nhóm,
cân bằng khối khi ghép nhiều khối đặc trưng. Mỗi notebook train **cả có mask và không mask** và in bảng so sánh.

Số lần chạy: 4 = 2 cách chia × 2 chế độ mask. Tên cấu hình: `linear_<mask|nomask>`, vd. `linear_mask`.

## Kết quả lưu ở `/kaggle/working/svm_color/` (local: `outputs/svm_color/`)

| File | Nội dung |
|---|---|
| `results.csv` | 1 dòng = (cấu hình, cách chia, tập đánh giá): accuracy, precision / recall / F1 macro, `*_std` (bootstrap 1000 lần), F1 từng lớp, ma trận nhầm lẫn `cm`, `best_params`, `cv_f1`, `n_features`, `n_iter`, `converged`, `best_at_edge`, `fit_seconds`. Notebook `compare` đọc file này. |
| `confusion_best.png` | Ma trận nhầm lẫn của cấu hình tốt nhất theo val (test và external) |

## Công trình liên quan (cách làm tương tự)

Các bài báo về phân loại độ chín chuối có cách làm tương tự notebook này. Ghi lại để đối chiếu và trích dẫn trong báo cáo (phần *công trình liên quan*).

| Bài báo | Giống | Khác |
|---|---|---|
| Mendoza & Aguilera (2004) | Đặc trưng màu của vỏ (sau khi tách nền) + bộ phân loại thống kê | Dùng L\*a\*b\*, tỉ lệ đốm nâu, độ tương phản; 7 mức chín, 49 mẫu |
| Mazen & Nashat (2019) | Đặc trưng màu + thống kê kết cấu, 4 mức chín | Thêm đặc trưng đốm nâu và kết cấu Tamura; dùng mạng nơ-ron (ANN) |
| Zhu & Spachos (2021) | Đặc trưng màu + kết cấu, bộ phân loại **SVM** | Thêm tầng YOLOv3 tìm vùng vỏ hỏng; dữ liệu 150 ảnh tự chụp |
| Zhuang et al. (2019) | Đặc trưng màu, so sánh nhiều bộ phân loại trong đó có SVM | Kết hợp thêm HOG và kết cấu |

- Mendoza, F., & Aguilera, J. M. (2004). Application of image analysis for classification of ripening bananas. *Journal of Food Science*, 69(9), E471–E477.
- Mazen, F. M. A., & Nashat, A. A. (2019). Ripeness classification of bananas using an artificial neural network. *Arabian Journal for Science and Engineering*, 44(8), 6901–6910. doi:10.1007/s13369-018-03695-5
- Zhu, L., & Spachos, P. (2021). Support vector machine and YOLO for a mobile food grading system. *Internet of Things*, 100359. doi:10.1016/j.iot.2021.100359 (arXiv:2101.01418)
- Zhuang, J., Hou, C., Tang, Y., He, Y., Guo, Q., Miao, A., Zhong, Z., & Luo, S. (2019). Assessment of external properties for identifying banana fruit maturity stages using optical imaging techniques. *Sensors*, 19(13), 2910. doi:10.3390/s19132910
- Baglat, P., Hayat, A., Mendonça, F., Gupta, A., Mostafa, S. S., & Morgado-Dias, F. (2023). Non-destructive banana ripeness detection using shallow and deep learning: A systematic review. *Sensors*, 23(2), 738. doi:10.3390/s23020738

## Tham khảo

- scikit-learn: [`SVC`](https://scikit-learn.org/stable/modules/svm.html),
  [`GridSearchCV`](https://scikit-learn.org/stable/modules/grid_search.html),
  [`PredefinedSplit`](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.PredefinedSplit.html).
- Gonzalez, R. C., & Woods, R. E. (2018). *Digital Image Processing* (4th ed.). (thống kê của histogram)
- Cortes, C., & Vapnik, V. (1995). Support-vector networks. *Machine Learning*, 20(3), 273–297.
