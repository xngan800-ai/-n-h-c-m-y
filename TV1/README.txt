# GÓI BÀN GIAO TV1 — UN DESA HOUSEHOLD SIZE & COMPOSITION 2026

## 1. THÀNH PHẦN

- `01_eda_preprocessing.ipynb`: Notebook EDA, làm sạch dữ liệu, gán nhãn, Feature Engineering, Sensitivity Analysis (phần TV1), khởi tạo preprocessor và xuất CSV.
- `preprocessing.py`: Module tiền xử lý dùng chung đã sửa lỗi, loại bỏ Q/R theo quyết định của nhóm.
- `dataset_877_clean.csv`: 877 dòng có nhãn, giữ nguyên giá trị thiếu (NaN) ở các biến đầu vào.
- `japan_germany_unlabeled.csv`: 9 dòng chưa có nhãn (Japan 5, Germany 4), có cùng 32 đặc trưng X và cùng thứ tự cột với file clean.
- `figures_eda/`: Các biểu đồ EDA được notebook xuất ở độ phân giải 300 DPI.
- `undesa_pd_2026_hh-size-composition.xlsx`: File Excel nguồn dùng để chạy lại notebook.

## 2. CÁCH CHẠY

1. Giải nén toàn bộ gói vào cùng một thư mục.
2. Cài đặt các thư viện cần thiết:

```bash
pip install numpy pandas openpyxl matplotlib "scikit-learn>=1.2" jupyter
```

3. Mở notebook bằng Jupyter Notebook, JupyterLab, Google colab hoặc VS Code.
4. Chọn kernel có đầy đủ thư viện đã cài đặt.
5. Chọn **Restart Kernel and Run All** để chạy lại toàn bộ notebook.

Lưu ý: File `preprocessing.py` và `undesa_pd_2026_hh-size-composition.xlsx` phải nằm cùng thư mục với notebook để có thể import module.

## 3. QUY ƯỚC ĐÃ CHỐT

- Loại bỏ 10 cột rò rỉ dữ liệu trực tiếp + 6 cột định danh + 2 cột Q/R theo quyết định của nhóm = 18 cột nguồn.
- Bộ dữ liệu có 32 đặc trưng X, 877 mẫu có nhãn và 147 quốc gia/vùng lãnh thổ.
- `label_fixed` là nhãn mục tiêu chính theo ngưỡng 15% và 30%.
- `label_quantile` là nhãn phụ phục vụ Sensitivity Analysis.
- Hai file CSV giữ nguyên giá trị thiếu NaN (ô trống), không thực hiện điền khuyết trước khi chia Train/Test.
- Preprocessor trong notebook chỉ được KHỞI TẠO, KHÔNG FIT trên toàn bộ dữ liệu.

## 4. PHẠM VI CÔNG VIỆC TV1

Notebook này hoàn thành phần công việc được phân công cho TV1.

TV1 không thực hiện:
- Chia tập Train/Test.
- Huấn luyện và tối ưu mô hình.
- Đánh giá mô hình.
- SMOTE / Class Weighting.
- SHAP và giải thích mô hình.

Các nội dung trên thuộc phạm vi công việc của TV2–TV4.

**Lưu ý dành cho TV2/TV3:** Khi sử dụng `preprocessing.py`, phải đặt preprocessor trong Pipeline và chỉ fit trên tập Train của từng fold Cross-Validation để tránh rò rỉ dữ liệu.

---

**Bàn giao bởi:** TV1  
**Dự án:** UN DESA Household Size & Composition 2026
