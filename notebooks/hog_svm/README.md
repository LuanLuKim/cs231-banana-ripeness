# `hog_svm.ipynb`: HOG + SVM

Phân loại 4 mức độ chín dựa vào **hình dạng và kết cấu** (cạnh, đốm, vết nhăn trên vỏ) thay vì màu.

```
ảnh 224×224 (+ tô trắng nền theo mask) ──► resize 128×128 ──► HOG 1764 chiều ──► StandardScaler ──► SVM ──► nhãn
```

Phần huấn luyện và đánh giá **giống hệt** `svm_color`, chỉ khác đặc trưng. So sánh 2 notebook này trả lời câu hỏi:
màu hay hình dạng quan trọng hơn khi xác định độ chín?

## Chạy trên Kaggle

1. Đã chạy notebook `preprocessing` (output có `manifest.csv`, `images/`, `masks/`).
2. Tạo notebook mới, **File → Import Notebook** → chọn `hog_svm.ipynb`.
3. **Settings → Internet = On** (cell đầu clone code `src/` từ GitHub). CPU là đủ.
4. **Add Input** = output của notebook `preprocessing`. Sửa `DATA_DIR` ở mục 1.
5. **Run All** (RBF trên 1764 chiều là phần chậm nhất). Xong thì **Save Version**.

## Notebook làm gì

| Mục | Nội dung | Code dùng |
|---|---|---|
| 1. Tham số | Đường dẫn, tham số HOG, lựa chọn màu / mask / kernel, lưới tham số SVM | |
| 2. Đọc dữ liệu | Đọc `manifest.csv` | `src.preprocess.load_manifest` |
| 3. Đặc trưng HOG | Hàm `hog_features` viết ngay trong notebook; hình minh hoạ HOG mỗi lớp | `skimage.feature.hog` |
| 4. Huấn luyện | 16 lần chạy = 2 cách chia × 2 kernel × 2 màu × 2 mask | `sklearn` `GridSearchCV`, `SVC` |
| 5. Kết quả | Bảng macro-F1 ± std cho test và external, bảng so từng lựa chọn | `src.evaluate.summary_table` |
| 6. Cấu hình tốt nhất | Chọn theo **val**, ma trận nhầm lẫn, F1 từng lớp | `src.evaluate.plot_confusion` |
| 7. Ảnh bị nhầm | Xem ảnh test bị nhầm | |

### HOG (Dalal & Triggs, 2005)

1. Tính gradient (độ lớn, hướng) tại mỗi pixel.
2. Chia ảnh 128×128 thành cell 16×16 → lưới 8×8 cell. Mỗi cell: histogram 9 bin hướng (0–180°), có trọng số theo độ lớn gradient.
3. Gom 2×2 cell thành 1 block, chuẩn hoá L2-Hys (giảm ảnh hưởng của độ sáng). Có 7×7 block chồng nhau.
4. Nối lại: 7 × 7 × (2 × 2) × 9 = **1764 chiều**.

Các lựa chọn được so sánh:

- `color_mode = "gray"`: HOG trên ảnh xám.
  `color_mode = "rgb"`: `hog(..., channel_axis=-1)`, mỗi pixel lấy gradient của **kênh màu mạnh nhất** (cách bài báo
  gốc làm với ảnh màu), số chiều vẫn là 1764.
- `use_mask = True`: tô trắng nền ngoài mask Otsu trước khi tính HOG, để cạnh của nền không lọt vào đặc trưng.

### Huấn luyện và chọn tham số

Giống `svm_color`: `Pipeline(StandardScaler, SVC)`, `class_weight="balanced"`, `GridSearchCV` trên 5 fold theo nhóm
có sẵn trong manifest, chấm theo macro-F1. Lưới: linear `C ∈ {0.001, 0.01, 0.1, 1}`;
RBF `C ∈ {1, 10, 100}`, `gamma ∈ {scale, 1e-4, 1e-3}` (đặc trưng nhiều chiều nên `gamma` nhỏ hơn bên màu).
Điều kiện dừng cũng giống `svm_color`: SMO chạy đến khi hội tụ (`tol=1e-3`), `max_iter=MAX_ITER` (1 000 000) chỉ là
ngưỡng an toàn; số vòng thực tế lưu ở cột `n_iter` / `converged` trong `results.csv`.

Quy tắc dùng dữ liệu: **train** để chọn tham số → **val** để chọn cấu hình → **test / external** chỉ để báo cáo.
Hai cách chia `mixed` / `external`: xem `../svm_color/README.md`.

## Kết quả lưu ở `/kaggle/working/hog_svm/`

| File | Nội dung |
|---|---|
| `results.csv` | Cùng định dạng với `svm_color` (notebook `compare` đọc file này), thêm cột `color_mode` |
| `hog_examples.png` | Ảnh và HOG tương ứng của mỗi lớp (cho slide phương pháp) |
| `confusion_best.png` | Ma trận nhầm lẫn của cấu hình tốt nhất (test và external) |

Tên cấu hình: `<kernel>_<gray|rgb>_<mask|nomask>`, vd. `rbf_gray_mask`.

## Muốn thử thêm

Sửa mục 1: `PIXELS_PER_CELL = 8` (bắt chi tiết đốm nâu nhỏ hơn, số chiều tăng ~4,5 lần, chậm hơn),
`ORIENTATIONS = 12`, `HOG_SIZE = 192`.

## Công trình liên quan (cách làm tương tự)

Các bài báo về phân loại độ chín chuối có cách làm tương tự notebook này. Ghi lại để đối chiếu và trích dẫn trong báo cáo (phần *công trình liên quan*).

| Bài báo | Giống | Khác |
|---|---|---|
| Zhuang et al. (2019) | Dùng **HOG** mô tả hình dạng cục bộ của quả chuối, so sánh nhiều bộ phân loại trong đó có **SVM** | Ghép HOG với đặc trưng màu và kết cấu; ảnh chụp trong điều kiện kiểm soát |
| Zhu & Spachos (2021) | SVM trên đặc trưng thủ công (màu + kết cấu) | Không dùng HOG; thêm YOLOv3 |

- Zhuang, J., Hou, C., Tang, Y., He, Y., Guo, Q., Miao, A., Zhong, Z., & Luo, S. (2019). Assessment of external properties for identifying banana fruit maturity stages using optical imaging techniques. *Sensors*, 19(13), 2910. doi:10.3390/s19132910
- Zhu, L., & Spachos, P. (2021). Support vector machine and YOLO for a mobile food grading system. *Internet of Things*, 100359. doi:10.1016/j.iot.2021.100359 (arXiv:2101.01418)
- Baglat, P., Hayat, A., Mendonça, F., Gupta, A., Mostafa, S. S., & Morgado-Dias, F. (2023). Non-destructive banana ripeness detection using shallow and deep learning: A systematic review. *Sensors*, 23(2), 738. doi:10.3390/s23020738

## Tham khảo

- Dalal, N., & Triggs, B. (2005). Histograms of oriented gradients for human detection. *CVPR 2005*, 886–893.
- scikit-image: [`skimage.feature.hog`](https://scikit-image.org/docs/stable/api/skimage.feature.html#skimage.feature.hog)
  và ví dụ [Histogram of Oriented Gradients](https://scikit-image.org/docs/stable/auto_examples/features_detection/plot_hog.html).
- scikit-learn: [`SVC`](https://scikit-learn.org/stable/modules/svm.html),
  [`GridSearchCV`](https://scikit-learn.org/stable/modules/grid_search.html).
