"""
preprocessing.py  –  MODULE DÙNG CHUNG CỦA NHÓM (TV1 viết, TV2 / TV3 / TV4 import)

File này chứa 3 thứ:
  (A) CÁC THÔNG SỐ CHUNG  : seed, tên cột đáp án, danh sách cột bị loại...  (để cả nhóm dùng cùng một quy ước)
  (B) CÁC HÀM TIỆN ÍCH     : đọc dữ liệu, tạo biến mới, liệt kê cột bị loại, lấy danh sách cột đầu vào X
  (C) HÀM build_preprocessor(): tạo bộ tiền xử lý (điền khuyết + chuẩn hóa + mã hóa One-Hot)

Cách dùng ở notebook của TV2 / TV3 / TV4:
    import pandas as pd
    from preprocessing import build_preprocessor, get_feature_cols, GROUP_COL, TARGET_FIXED, RANDOM_STATE
    df  = pd.read_csv("dataset_877_clean.csv")
    cot_X = get_feature_cols(df)                    # danh sách cột đầu vào X
    X, y, nhom = df[cot_X], df[TARGET_FIXED], df[GROUP_COL]
    bo = build_preprocessor(cot_X)                  # CHƯA fit. Chỉ được .fit() trên tập Train!

CÁCH DÙNG ĐÚNG KHI HUẤN LUYỆN (bộ xử lý nằm TRONG Pipeline thì mỗi fold tự fit lại trên Train của fold đó):
    from sklearn.pipeline import Pipeline            # nếu dùng SMOTE thì dùng imblearn.pipeline.Pipeline
    model = Pipeline([("tien_xu_ly", build_preprocessor(cot_X)), ("mo_hinh", LogisticRegression(max_iter=3000))])
    cross_val_predict(model, X, y, groups=nhom, cv=StratifiedGroupKFold(5, shuffle=True, random_state=RANDOM_STATE))
KHÔNG tự gọi bo.fit_transform(X) trên cả 877 dòng rồi mới chia Train/Test (sẽ rò rỉ dữ liệu).
"""
import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer   # noqa: F401  (bắt buộc phải import trước IterativeImputer)
from sklearn.impute import IterativeImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# =====================================================================================
# (A) CÁC THÔNG SỐ CHUNG
# =====================================================================================
RANDOM_STATE = 42                      # số cố định cho mọi thứ ngẫu nhiên (theo quy tắc nhóm)
SHEET        = "HH size and composition 2026"   # tên sheet dữ liệu trong file Excel gốc
SKIPROWS     = 4                       # số dòng tiêu đề thừa ở đầu sheet

GROUP_COL    = "Country and area"      # cột A: dùng để chia Train/Test theo quốc gia
TARGET_RAW   = "Aged 65 years or over.1"   # cột Y gốc: % hộ có ít nhất 1 người từ 65 tuổi
TARGET_PCT   = "target_pct_aged65"     # bản sao của cột Y (đổi tên để không lẫn với cột đầu vào)
TARGET_FIXED = "label_fixed"           # nhãn 0/1/2 theo ngưỡng cố định 15% và 30%
TARGET_QUANT = "label_quantile"        # nhãn 0/1/2 theo tam phân vị (dùng cho nhánh Sensitivity)
BINS         = [-np.inf, 15, 30, np.inf]   # ranh giới 3 lớp: <15 | 15 đến <30 | >=30

# Vị trí cột (đếm từ 0 trong sheet gốc, sau khi bỏ 4 dòng đầu). Đổi sang chữ cột Excel:
LEAK_IDX = [18, 19, 23, 24, 25, 26, 27, 28, 29, 30]   # S, T, X, Y, Z, AA..AE : 10 cột rò rỉ (chứa thông tin tuổi 60+/65+)
ID_IDX   = [1, 2, 3, 4, 7, 9]                         # B, C, D, E, H, J     : 6 cột mã định danh

# Rò rỉ GIÁN TIẾP: 3 cột tuổi chủ hộ (Q + R + T) cộng lại gần bằng 100, nên Q và R gần như tái tạo lại cột T đã bị loại.
# True  = loại thêm 2 cột Q, R (đề xuất của TV1)       = giữ đúng 10 cột như kế hoạch gốc
DROP_HEAD_AGE_COLS = True
HEAD_AGE_IDX = [16, 17]                               # Q, R

CAT_COLS  = ["SDG region name", "Data source category"]               # 2 cột chữ -> One-Hot
NEW_FEATS = ["child_to_hh_ratio", "shrinking_hh_index", "year_centered"]   # 3 biến mới tạo ở GĐ3


# =====================================================================================
# (B) CÁC HÀM TIỆN ÍCH
# =====================================================================================
def load_raw(path):
    """Đọc file Excel gốc: bỏ 4 dòng đầu, đổi '..' thành NaN, ép các cột số liệu về kiểu số."""
    df = pd.read_excel(path, sheet_name=SHEET, skiprows=SKIPROWS)
    df = df.replace("..", np.nan)                    # ".." nghĩa là không có số liệu
    for ten_cot in df.columns[10:]:                  # từ cột thứ 10 trở đi là số liệu
        df[ten_cot] = pd.to_numeric(df[ten_cot], errors="coerce")
    return df


def add_features(df):
    """Tạo 3 biến mới (GĐ3).
    Mỗi biến chỉ tính từ chính dòng đó nên không gây rò rỉ dữ liệu.
    """

    # Kiểm tra các cột cần thiết có tồn tại hay không
    required_cols = [
        "Average household size (number of members)",
        "Under age 15 years among all households",
        "1 member",
        "Couple only",
        "Reference year"
    ]

    # Tìm các cột còn thiếu
    missing_cols = [c for c in required_cols if c not in df.columns]

    # Báo lỗi nếu thiếu cột
    if missing_cols:
        raise ValueError(
            f"Thiếu cột cần thiết để tạo đặc trưng: {missing_cols}"
        )

    # Tạo bản sao để không làm thay đổi DataFrame gốc
    out = df.copy()

    # Lấy quy mô hộ gia đình, tránh chia cho 0
    quy_mo_ho = out[
        "Average household size (number of members)"
    ].where(lambda s: s > 0)

    # Tỷ lệ trẻ em dưới 15 tuổi trên quy mô hộ
    out["child_to_hh_ratio"] = (
        out["Under age 15 years among all households"] / quy_mo_ho
    )

    # Chỉ số hộ nhỏ: hộ 1 người + hộ chỉ có cặp vợ chồng
    out["shrinking_hh_index"] = (
        out["1 member"] + out["Couple only"]
    )

    # Năm tham chiếu được đưa về quanh mốc 2000
    out["year_centered"] = out["Reference year"] - 2000

    return out


def columns_to_drop(df_raw):
    """Trả về TÊN các cột phải xóa khỏi X: 10 cột rò rỉ + 6 cột ID (+ 2 cột tuổi chủ hộ nếu DROP_HEAD_AGE_COLS=True)."""
    vi_tri = LEAK_IDX + ID_IDX + (HEAD_AGE_IDX if DROP_HEAD_AGE_COLS else [])
    return [df_raw.columns[i] for i in vi_tri]       # đổi từ vị trí sang tên cột


def get_feature_cols(df_clean):
    """Danh sách cột đầu vào X = mọi cột của bảng sạch TRỪ: tên quốc gia, năm gốc, và các cột đáp án/nhãn."""
    khong_phai_X = {GROUP_COL, "Reference year", TARGET_RAW, TARGET_PCT, TARGET_FIXED, TARGET_QUANT}
    return [c for c in df_clean.columns if c not in khong_phai_X]


# =====================================================================================
# (C) BỘ TIỀN XỬ LÝ
# =====================================================================================
def build_preprocessor(feature_cols):
    """
    Tạo bộ tiền xử lý CHƯA fit:
    - Biến số: IterativeImputer + StandardScaler.
    - Biến phân loại: OneHotEncoder.

    Chỉ được fit trên tập Train hoặc Train fold.
    """

    # 1. Tách biến số và biến phân loại.
    cot_so = [c for c in feature_cols if c not in CAT_COLS]

    cot_chu = [c for c in feature_cols if c in CAT_COLS]

    # Kiểm tra đủ hai cột phân loại.
    if set(cot_chu) != set(CAT_COLS):
        raise ValueError(f"Thiếu cột phân loại: {set(CAT_COLS) - set(cot_chu)}")

    # 2. Thiết lập giới hạn theo từng biến số.
    min_values = np.zeros(len(cot_so), dtype=float)
    max_values = np.full(len(cot_so), 100.0, dtype=float)

    for i, col in enumerate(cot_so):

        # Quy mô hộ trung bình: giới hạn từ 0 đến 20.
        if col == "Average household size (number of members)":
            min_values[i] = 0
            max_values[i] = 20

        # Biến năm có thể âm, không giới hạn 0 đến 100.
        elif col == "year_centered":
            min_values[i] = -np.inf
            max_values[i] = np.inf

    # 3. Pipeline xử lý biến số.
    nhanh_so = Pipeline([
        (
            "dien_khuyet",
            IterativeImputer(
                max_iter=30,
                min_value=min_values,
                max_value=max_values,
                random_state=RANDOM_STATE,
                sample_posterior=False,
                initial_strategy="median",
                skip_complete=False
            )
        ),
        (
            "chuan_hoa",
            StandardScaler()
        )
    ])

    # 4. Mã hóa biến phân loại.
    # sparse_output=False để tương thích với pandas output.
    nhanh_chu = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

    # 5. Ghép hai nhánh xử lý.
    bo = ColumnTransformer([("so", nhanh_so, cot_so),
            ("chu", nhanh_chu, cot_chu)], verbose_feature_names_out=False)

    # Trả kết quả dưới dạng DataFrame có tên cột.
    bo.set_output(transform="pandas")
    return bo
