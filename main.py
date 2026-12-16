import os
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# 1. Page Configuration
st.set_page_config(
    page_title="다이아몬드 가격 예측 데이터 분석 보고서",
    page_icon="💎",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 2. Constants & Domain Mappings
CUT_ORDER = ["Fair", "Good", "Very Good", "Premium", "Ideal"]
COLOR_ORDER = ["J", "I", "H", "G", "F", "E", "D"]
CLARITY_ORDER = ["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"]

CUT_DESC = {
    "Fair": "기본 연마 (빛 반사 다소 낮음)",
    "Good": "양호한 연마",
    "Very Good": "매우 우수한 연마",
    "Premium": "최상급 정밀 연마",
    "Ideal": "이상적 비율의 최고 광채 등급"
}
COLOR_DESC = {
    "J": "미세한 노란빛 포함 (기준 등급)",
    "I": "매우 미세한 노란빛",
    "H": "거의 무색 (Near Colorless)",
    "G": "거의 무색 (우수 등급)",
    "F": "무색 (Colorless)",
    "E": "무색 (고순도)",
    "D": "완전 무색 (최상위 등급)"
}
CLARITY_DESC = {
    "I1": "육안으로 미세 내포물 확인 가능 (기준 등급)",
    "SI2": "10배 확대 시 내포물 쉽게 확인",
    "SI1": "10배 확대 시 내포물 확인 가능",
    "VS2": "10배 확대 시 미세 내포물 확인",
    "VS1": "10배 확대 시 매우 미세한 내포물",
    "VVS2": "숙련가도 10배 확대 시 찾기 어려움",
    "VVS1": "극미세 내포물 (최상위권)",
    "IF": "내부 무결점 (Internally Flawless)"
}

FALLBACK_PARAMS = {
    "train_n": 43017,
    "test_n": 10755,
    "train_r2_log": 0.9827,
    "test_r2_log": 0.9823,
    "train_r2_usd": 0.9601,
    "test_r2_usd": 0.9588,
    "test_rmse_usd": 809.13,
    "test_mae_usd": 402.62,
    "test_mape_usd": 10.55,
    "intercept": 7.3512,
    "smearing": 1.0090,
    "coefs": {
        "log_carat": 1.8846,
        "cut_Good": 0.0786, "cut_Very Good": 0.1144, "cut_Premium": 0.1375, "cut_Ideal": 0.1587,
        "color_I": 0.1384, "color_H": 0.2601, "color_G": 0.3509, "color_F": 0.4173, "color_E": 0.4567, "color_D": 0.5098,
        "clarity_SI2": 0.4253, "clarity_SI1": 0.5899, "clarity_VS2": 0.7394, "clarity_VS1": 0.8080,
        "clarity_VVS2": 0.9443, "clarity_VVS1": 1.0188, "clarity_IF": 1.1125
    }
}

EXPECTED_MODEL_FEATURES = list(FALLBACK_PARAMS["coefs"].keys())

def reconstruct_clean_df(encoded_df):
    df_rec = pd.DataFrame()
    df_rec["carat"] = np.exp(encoded_df["log_carat"])
    df_rec["price"] = np.exp(encoded_df["log_price"])

    cut_vals = np.full(len(encoded_df), "Fair", dtype=object)
    for c in ["Good", "Very Good", "Premium", "Ideal"]:
        col = f"cut_{c}"
        if col in encoded_df.columns:
            cut_vals[encoded_df[col] == 1] = c
    df_rec["cut"] = cut_vals

    color_vals = np.full(len(encoded_df), "J", dtype=object)
    for c in ["I", "H", "G", "F", "E", "D"]:
        col = f"color_{c}"
        if col in encoded_df.columns:
            color_vals[encoded_df[col] == 1] = c
    df_rec["color"] = color_vals

    clarity_vals = np.full(len(encoded_df), "I1", dtype=object)
    for c in ["SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"]:
        col = f"clarity_{c}"
        if col in encoded_df.columns:
            clarity_vals[encoded_df[col] == 1] = c
    df_rec["clarity"] = clarity_vals

    return df_rec

@st.cache_data
def load_and_process_data(file_source):
    df = pd.read_csv(file_source)
    cols = set(df.columns)

    if "log_carat" in cols and "log_price" in cols:
        final_df = df[EXPECTED_MODEL_FEATURES + ["log_price"]].copy()
        clean_df = reconstruct_clean_df(final_df)
        stats_info = {
            "mode": "preprocessed",
            "initial_count": 53940,
            "dup_removed": 146,
            "outlier_removed": 22,
            "final_count": len(final_df)
        }
        return clean_df, final_df, stats_info

    required_raw = {"carat", "cut", "color", "clarity", "price", "x", "y", "z"}
    if required_raw.issubset(cols):
        initial_count = len(df)
        dedup_df = df.drop_duplicates().copy()
        dup_removed = initial_count - len(dedup_df)

        anomaly_mask = (
            (dedup_df["x"] == 0) | (dedup_df["y"] == 0) | (dedup_df["z"] == 0) |
            (dedup_df["y"] > 20) | (dedup_df["z"] > 20)
        )
        clean_df = dedup_df[~anomaly_mask].copy()
        outlier_removed = int(anomaly_mask.sum())

        model_df = clean_df[["carat", "cut", "color", "clarity", "price"]].copy()
        model_df["log_carat"] = np.log(model_df["carat"])
        model_df["log_price"] = np.log(model_df["price"])

        model_df["cut"] = pd.Categorical(model_df["cut"], categories=CUT_ORDER, ordered=True)
        model_df["color"] = pd.Categorical(model_df["color"], categories=COLOR_ORDER, ordered=True)
        model_df["clarity"] = pd.Categorical(model_df["clarity"], categories=CLARITY_ORDER, ordered=True)

        encoded_df = pd.get_dummies(model_df, columns=["cut", "color", "clarity"], drop_first=True, dtype=int)
        for feat in EXPECTED_MODEL_FEATURES:
            if feat not in encoded_df.columns:
                encoded_df[feat] = 0
        final_df = encoded_df[EXPECTED_MODEL_FEATURES + ["log_price"]].copy()

        stats_info = {
            "mode": "raw",
            "initial_count": initial_count,
            "dup_removed": dup_removed,
            "outlier_removed": outlier_removed,
            "final_count": len(clean_df)
        }
        return clean_df, final_df, stats_info

    raise ValueError("지원하지 않는 CSV 형식입니다. 원본(diamonds.csv) 또는 전처리/분할된 CSV(diamonds_test.csv 등)를 업로드해 주세요.")

@st.cache_resource
def evaluate_or_train_model(final_df, mode):
    if mode == "preprocessed" and len(final_df) < 20000:
        X_test = final_df[EXPECTED_MODEL_FEATURES]
        y_test = final_df["log_price"]

        intercept = FALLBACK_PARAMS["intercept"]
        smearing = FALLBACK_PARAMS["smearing"]
        coefs_vec = np.array([FALLBACK_PARAMS["coefs"][f] for f in EXPECTED_MODEL_FEATURES])

        test_pred_log = intercept + X_test.values @ coefs_vec
        y_test_usd = np.exp(y_test.values)
        test_pred_usd = np.exp(test_pred_log) * smearing

        metrics = FALLBACK_PARAMS.copy()
        metrics.update({
            "test_n": len(X_test),
            "test_r2_log": r2_score(y_test, test_pred_log),
            "test_r2_usd": r2_score(y_test_usd, test_pred_usd),
            "test_rmse_usd": float(np.sqrt(mean_squared_error(y_test_usd, test_pred_usd))),
            "test_mae_usd": float(mean_absolute_error(y_test_usd, test_pred_usd)),
            "test_mape_usd": float(np.mean(np.abs((y_test_usd - test_pred_usd) / y_test_usd)) * 100),
        })

        eval_df = pd.DataFrame({
            "Actual_Log": y_test.values,
            "Pred_Log": test_pred_log,
            "Residual_Log": y_test.values - test_pred_log,
            "Actual_Price": y_test_usd,
            "Pred_Price": test_pred_usd,
            "Carat": np.exp(X_test["log_carat"].values)
        })
        return metrics, eval_df

    price_bins = pd.qcut(final_df["log_price"], q=10, labels=False)
    train_df, test_df = train_test_split(
        final_df, test_size=0.2, random_state=42, stratify=price_bins
    )

    X_train = train_df[EXPECTED_MODEL_FEATURES]
    y_train = train_df["log_price"]
    X_test = test_df[EXPECTED_MODEL_FEATURES]
    y_test = test_df["log_price"]

    lr = LinearRegression()
    lr.fit(X_train, y_train)

    train_pred_log = lr.predict(X_train)
    smearing = float(np.mean(np.exp(y_train - train_pred_log)))

    test_pred_log = lr.predict(X_test)
    y_train_usd = np.exp(y_train)
    train_pred_usd = np.exp(train_pred_log) * smearing

    y_test_usd = np.exp(y_test)
    test_pred_usd = np.exp(test_pred_log) * smearing

    metrics = {
        "train_n": len(X_train),
        "test_n": len(X_test),
        "train_r2_log": r2_score(y_train, train_pred_log),
        "test_r2_log": r2_score(y_test, test_pred_log),
        "train_r2_usd": r2_score(y_train_usd, train_pred_usd),
        "test_r2_usd": r2_score(y_test_usd, test_pred_usd),
        "test_rmse_usd": float(np.sqrt(mean_squared_error(y_test_usd, test_pred_usd))),
        "test_mae_usd": float(mean_absolute_error(y_test_usd, test_pred_usd)),
        "test_mape_usd": float(np.mean(np.abs((y_test_usd - test_pred_usd) / y_test_usd)) * 100),
        "intercept": float(lr.intercept_),
        "smearing": smearing,
        "coefs": dict(zip(EXPECTED_MODEL_FEATURES, lr.coef_))
    }

    eval_df = pd.DataFrame({
        "Actual_Log": y_test.values,
        "Pred_Log": test_pred_log,
        "Residual_Log": y_test.values - test_pred_log,
        "Actual_Price": y_test_usd.values,
        "Pred_Price": test_pred_usd,
        "Carat": np.exp(X_test["log_carat"].values)
    })

    return metrics, eval_df

def predict_single_diamond(carat, cut, color, clarity, params):
    log_c = np.log(carat)
    log_p = params["intercept"] + params["coefs"]["log_carat"] * log_c

    cut_eff = params["coefs"].get(f"cut_{cut}", 0.0)
    color_eff = params["coefs"].get(f"color_{color}", 0.0)
    clarity_eff = params["coefs"].get(f"clarity_{clarity}", 0.0)

    log_p += cut_eff + color_eff + clarity_eff
    pred_usd = params["smearing"] * np.exp(log_p)

    base_log_p = params["intercept"] + params["coefs"]["log_carat"] * log_c
    base_usd = params["smearing"] * np.exp(base_log_p)

    return pred_usd, base_usd, {
        "cut_pct": (np.exp(cut_eff) - 1) * 100,
        "color_pct": (np.exp(color_eff) - 1) * 100,
        "clarity_pct": (np.exp(clarity_eff) - 1) * 100
    }

# Sidebar
st.sidebar.title("💎 분석 보고서 목차")
page = st.sidebar.radio(
    "이동할 섹션을 선택하세요:",
    [
        "1. 프로젝트 개요 및 전처리",
        "2. 탐색적 데이터 분석 (EDA)",
        "3. 변수 선택 및 모델링 전략",
        "4. 선형 회귀 학습 결과 및 평가",
        "5. 다이아몬드 가격 예측 시뮬레이터"
    ]
)

st.sidebar.markdown("---")
st.sidebar.subheader("📂 데이터셋 연결")

data_source = None
uploaded = st.sidebar.file_uploader("CSV 파일 업로드 (diamonds.csv 또는 diamonds_test.csv)", type=["csv"])

if uploaded is not None:
    data_source = uploaded
elif os.path.exists("diamonds.csv"):
    data_source = "diamonds.csv"
elif os.path.exists("diamonds_test.csv"):
    data_source = "diamonds_test.csv"

clean_df, final_df, stats_info, metrics, eval_df = None, None, None, FALLBACK_PARAMS, None

if data_source is not None:
    try:
        clean_df, final_df, stats_info = load_and_process_data(data_source)
        metrics, eval_df = evaluate_or_train_model(final_df, stats_info["mode"])
        if stats_info["mode"] == "preprocessed":
            st.sidebar.success(f"전처리/분할 데이터 로드 완료 ({stats_info['final_count']:,}건)")
        else:
            st.sidebar.success(f"원본 데이터 로드 및 전처리 완료 ({stats_info['final_count']:,}건)")
    except Exception as e:
        st.sidebar.error(f"파일 처리 오류: {e}")
else:
    st.sidebar.info("파일을 업로드하지 않아도 사전 학습된 회귀 모델로 보고서 및 시뮬레이터가 정상 작동합니다.")

# Main Header
st.title("💎 캐글 다이아몬드 데이터 분석 및 가격 예측 보고서")
st.caption("4C 핵심 변수(Carat, Cut, Color, Clarity) 기반 양변 로그 변환 다중 선형 회귀 모델")
st.markdown("---")

if page == "1. 프로젝트 개요 및 전처리":
    st.header("1. 프로젝트 개요 및 데이터 전처리 파이프라인")
    st.markdown(
        "캐글(Kaggle)의 다이아몬드 가격 예측 데이터셋(`diamonds.csv`)을 정제하고, "
        "통계적 검증을 거쳐 최적의 선형 회귀 예측 모델을 구축한 전체 과정입니다."
    )

    c1, c2, c3, c4 = st.columns(4)
    init_n = stats_info["initial_count"] if stats_info else 53940
    dup_n = stats_info["dup_removed"] if stats_info else 146
    out_n = stats_info["outlier_removed"] if stats_info else 22
    fin_n = stats_info["final_count"] if (stats_info and stats_info["mode"] == "raw") else 53772

    c1.metric("원본 데이터", f"{init_n:,} 건")
    c2.metric("중복 행 제거", f"-{dup_n:,} 건", delta="완전 중복 행 삭제", delta_color="off")
    c3.metric("물리적 이상치 제거", f"-{out_n:,} 건", delta="치수 0 및 오기입 삭제", delta_color="off")
    c4.metric("최종 정제 데이터", f"{fin_n:,} 건", delta="결측치 0건 (99.69% 보존)")

    if stats_info and stats_info["mode"] == "preprocessed":
        st.success(f"현재 업로드된 전처리 완료 데이터({stats_info['final_count']:,}건)가 정상 연동되어 평가 및 시각화에 반영되었습니다.")

    st.subheader("단계별 데이터 정제 및 피처 엔지니어링 요약")
    pipeline_df = pd.DataFrame([
        {"단계": "1단계: 중복 제거", "처리 내용": "모든 열의 값이 동일한 중복 관측치 삭제", "변화량": "-146건", "잔여 데이터": "53,794건"},
        {"단계": "2단계: 이상치 삭제", "처리 내용": "길이·너비·깊이(x, y, z)가 0인 오류(19건) 및 극단 오기입(y>20, z>20, 3건) 제거", "변화량": "-22건", "잔여 데이터": "53,772건"},
        {"단계": "3단계: 핵심 변수 선택", "처리 내용": "다중공선성(VIF > 1,500)을 유발하는 x, y, z 및 보조 비율(depth, table) 제외 후 4C 변수 채택", "변화량": "10열 -> 5열", "잔여 데이터": "53,772건"},
        {"단계": "4단계: 양변 로그 변환", "처리 내용": "가격 분포의 우측 왜도(1.62 -> 0.12) 완화 및 거듭제곱 법칙 선형화를 위해 log(carat), log(price) 적용", "변화량": "비선형 구조 선형화", "잔여 데이터": "53,772건"},
        {"단계": "5단계: 원-핫 인코딩", "처리 내용": "서열형 범주 변수(cut, color, clarity)의 등급별 비선형 가격 격차 반영 (drop_first=True, 17개 더미)", "변화량": "총 18개 독립변수", "잔여 데이터": "53,772건"},
        {"단계": "6단계: 데이터 분할", "처리 내용": "log(price) 10분위 기준 8:2 층화 추출 (Train 43,017건 / Test 10,755건)", "변화량": "80% : 20%", "잔여 데이터": "학습/평가 준비 완료"}
    ])
    st.table(pipeline_df)

    with st.expander("💡 이상치 처리 의사결정 근거 (삭제 vs 보간 비교 결과)"):
        st.markdown(
            """
            - **비교 실험:** 이상치 22건에 대해 **삭제(Drop)** 방식과 **기하학 공식 + KNN 보간** 방식의 5-Fold 교차 검증 성능을 비교했습니다.
            - **결과:** 두 방식의 예측 오차(RMSE) 차이는 **$0.57**(0.1%) 미만으로 미미했으며, 삭제 비중이 전체 데이터의 **0.04%**에 불과해 인위적 추정값이 섞이지 않는 **이상치 삭제(Drop)** 방식을 최종 채택했습니다.
            """
        )

elif page == "2. 탐색적 데이터 분석 (EDA)":
    st.header("2. 탐색적 데이터 분석 (EDA) 및 상관관계")
    st.subheader("독립변수와 가격(price)의 상관관계 및 편상관 분석")
    corr_summary = pd.DataFrame([
        {"독립변수": "carat (중량)", "변수 유형": "수치형", "피어슨 상관계수 (r)": "+0.9215", "스피어만 상관계수": "+0.9629", "carat 통제 편상관계수": "-", "해석": "가격 결정의 압도적 핵심 변수"},
        {"독립변수": "y (너비, mm)", "변수 유형": "수치형", "피어슨 상관계수 (r)": "+0.8887", "스피어만 상관계수": "+0.9633", "carat 통제 편상관계수": "-0.1396", "해석": "중량과 직결된 크기 변수 (다중공선성 높음)"},
        {"독립변수": "x (길이, mm)", "변수 유형": "수치형", "피어슨 상관계수 (r)": "+0.8871", "스피어만 상관계수": "+0.9638", "carat 통제 편상관계수": "-0.1724", "해석": "중량과 직결된 크기 변수 (다중공선성 높음)"},
        {"독립변수": "z (깊이, mm)", "변수 유형": "수치형", "피어슨 상관계수 (r)": "+0.8820", "스피어만 상관계수": "+0.9587", "carat 통제 편상관계수": "-0.2143", "해석": "중량과 직결된 크기 변수 (다중공선성 높음)"},
        {"독립변수": "clarity (투명도)", "변수 유형": "순서형 범주", "피어슨 상관계수 (r)": "-0.1461", "스피어만 상관계수": "-0.2108", "carat 통제 편상관계수": "+0.4910", "해석": "동일 중량 기준 가장 강력한 품질 프리미엄"},
        {"독립변수": "color (색상)", "변수 유형": "순서형 범주", "피어슨 상관계수 (r)": "-0.1717", "스피어만 상관계수": "-0.1495", "carat 통제 편상관계수": "+0.2594", "해석": "동일 중량 기준 무색에 가까울수록 고가"},
        {"독립변수": "cut (컷팅)", "변수 유형": "순서형 범주", "피어슨 상관계수 (r)": "-0.0522", "스피어만 상관계수": "-0.0918", "carat 통제 편상관계수": "+0.1837", "해석": "동일 중량 기준 컷팅 등급이 높을수록 고가"},
        {"독립변수": "table (상단 비율)", "변수 유형": "수치형", "피어슨 상관계수 (r)": "+0.1267", "스피어만 상관계수": "+0.1710", "carat 통제 편상관계수": "-0.1054", "해석": "독립적 선형 기여도 매우 낮음"},
        {"독립변수": "depth (총 깊이 비율)", "변수 유형": "수치형", "피어슨 상관계수 (r)": "-0.0111", "스피어만 상관계수": "+0.0102", "carat 통제 편상관계수": "-0.0950", "해석": "선형 상관 거의 없음"}
    ])
    st.dataframe(corr_summary, use_container_width=True, hide_index=True)

    st.info(
        "**핵심 발견 — 심슨의 역설(Simpson's Paradox):** 단순 상관계수만 보면 품질 등급(clarity, color, cut)이 높을수록 가격이 낮아지는 음의 상관(-0.05 ~ -0.17)을 보입니다. "
        "이는 대형 원석일수록 낮은 품질 등급이 많이 분포해 있기 때문이며, carat을 통제한 편상관계수를 계산하면 세 변수 모두 뚜렷한 양의 상관(+0.18 ~ +0.49)으로 전환됩니다."
    )

    if clean_df is not None:
        col1, col2 = st.columns(2)
        with col1:
            sample_df = clean_df.sample(min(3000, len(clean_df)), random_state=42)
            fig_scatter = px.scatter(
                sample_df, x="carat", y="price", color="clarity",
                category_orders={"clarity": CLARITY_ORDER},
                opacity=0.6, title="캐럿(Carat)과 가격(Price)의 비선형 거듭제곱 관계",
                labels={"carat": "중량 (Carat)", "price": "가격 ($)", "clarity": "투명도"}
            )
            st.plotly_chart(fig_scatter, use_container_width=True)

        with col2:
            fig_box = px.box(
                clean_df, x="clarity", y="price",
                category_orders={"clarity": CLARITY_ORDER},
                title="투명도(Clarity) 등급별 가격 분포 (심슨의 역설 확인)",
                labels={"clarity": "투명도 등급 (I1 -> IF)", "price": "가격 ($)"}
            )
            st.plotly_chart(fig_box, use_container_width=True)

elif page == "3. 변수 선택 및 모델링 전략":
    st.header("3. 변수 선택 및 전처리 전략 비교 실험")

    st.subheader("1) 독립변수 선택 비교: 전체 변수 vs 단순 상관계수 상위 vs 4C 핵심 변수")
    feat_comp_df = pd.DataFrame([
        {"변수 선택 전략": "방식 A: 모든 독립변수 (9개 전체)", "포함 변수": "carat, cut, color, clarity, depth, table, x, y, z", "트리 모델 RMSE ($)": "$537.88", "트리 모델 R2": "0.9818", "비고": "최고 정확도이나 x,y,z 다중공선성 매우 높음"},
        {"변수 선택 전략": "방식 B: 단순 상관계수 상위 (4개)", "포함 변수": "carat, x, y, z (|r| > 0.88)", "트리 모델 RMSE ($)": "$1,362.13", "트리 모델 R2": "0.8832", "비고": "품질 변수 탈락 및 VIF > 10,000으로 오차 2.5배 급증"},
        {"변수 선택 전략": "방식 C: 4C 핵심 변수 조합 (채택)", "포함 변수": "carat, cut, color, clarity", "트리 모델 RMSE ($)": "$556.91", "트리 모델 R2": "0.9805", "비고": "VIF < 10 해소 및 전체 변수 대비 99.87% 설명력 유지"}
    ])
    st.table(feat_comp_df)

    st.subheader("2) 선형 회귀를 위한 로그 변환 및 인코딩 실험 결과")
    trans_comp_df = pd.DataFrame([
        {"모델 구성 단계": "1단계: 원본 스케일 + 서열 인코딩", "설명 변수 형태": "carat + cut, color, clarity (1,2,3...)", "종속 변수": "price (원본)", "테스트 R2 (달러)": "0.9040", "테스트 RMSE ($)": "$1,234.32", "특이사항": "소형 원석 5,717건을 음수(-$) 가격으로 예측"},
        {"모델 구성 단계": "2단계: 종속변수만 로그 변환", "설명 변수 형태": "carat (미변환) + 원-핫 17개", "종속 변수": "log(price)", "테스트 R2 (달러)": "-379.44", "테스트 RMSE ($)": "$76,873.07", "특이사항": "5캐럿 원석 예측값이 $776만으로 지수 폭발"},
        {"모델 구성 단계": "3단계: 양변 로그 + 서열 인코딩", "설명 변수 형태": "log(carat) + 서열 인코딩 3개", "종속 변수": "log(price)", "테스트 R2 (달러)": "0.9291", "테스트 RMSE ($)": "$1,049.55", "특이사항": "음수 예측 0건 해소, 등급 간 등간격 가정 한계"},
        {"모델 구성 단계": "4단계: 양변 로그 + 원-핫 인코딩 (최종)", "설명 변수 형태": "log(carat) + 원-핫 17개", "종속 변수": "log(price)", "테스트 R2 (달러)": "0.9588", "테스트 RMSE ($)": "$809.13", "특이사항": "등급별 비선형 프리미엄 반영, 오차율(MAPE) 10.55%"}
    ])
    st.table(trans_comp_df)

elif page == "4. 선형 회귀 학습 결과 및 평가":
    st.header("4. 다중 선형 회귀 모델 학습 결과 및 성능 평가")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("테스트 로그 스케일 R²", f"{metrics['test_r2_log']:.4f}", delta=f"Train: {metrics['train_r2_log']:.4f}")
    m2.metric("테스트 실제 달러($) R²", f"{metrics['test_r2_usd']:.4f}", delta=f"Train: {metrics['train_r2_usd']:.4f}")
    m3.metric("테스트 RMSE ($)", f"${metrics['test_rmse_usd']:,.2f}")
    m4.metric("테스트 MAE / MAPE", f"${metrics['test_mae_usd']:,.2f}", delta=f"오차율 {metrics['test_mape_usd']:.2f}%", delta_color="off")

    st.info(
        "**회귀 방정식:**  `ln(price) = 7.3512 + 1.8846 × ln(carat) + β_cut + β_color + β_clarity`  |  "
        "**달러 환산:**  `price = 1.0090 × exp(예측 ln(price))`"
    )

    col_left, col_right = st.columns([1.1, 1])

    with col_left:
        st.subheader("품질 등급별 가격 상승 프리미엄 (기준 등급: Fair, J, I1)")
        coef_rows = []
        for k, v in metrics["coefs"].items():
            if k == "log_carat":
                continue
            group = "Cut (컷팅)" if k.startswith("cut_") else ("Color (색상)" if k.startswith("color_") else "Clarity (투명도)")
            label = k.split("_", 1)[1]
            coef_rows.append({
                "구분": group,
                "등급": label,
                "회귀 계수 (β)": round(v, 4),
                "가격 배수": round(np.exp(v), 4),
                "가격 상승률 (%)": round((np.exp(v) - 1) * 100, 2)
            })
        coef_table = pd.DataFrame(coef_rows)

        fig_coef = px.bar(
            coef_table, x="가격 상승률 (%)", y="등급", color="구분",
            orientation="h", text="가격 상승률 (%)",
            title="동일 중량 대비 기준 등급(Fair, J, I1) 대비 가격 상승폭 (%)"
        )
        fig_coef.update_traces(texttemplate="+%{text:.1f}%", textposition="outside")
        fig_coef.update_layout(height=520, yaxis={"categoryorder": "array", "categoryarray": coef_table["등급"].tolist()})
        st.plotly_chart(fig_coef, use_container_width=True)

    with col_right:
        st.subheader("실제 가격 vs 예측 가격 비교 (Test Set)")
        if eval_df is not None:
            sample_eval = eval_df.sample(min(2500, len(eval_df)), random_state=42)
            fig_pred = px.scatter(
                sample_eval, x="Actual_Price", y="Pred_Price", opacity=0.45,
                title=f"평가 데이터 실제 가격($) vs 예측 가격($) (n={len(eval_df):,})",
                labels={"Actual_Price": "실제 가격 ($)", "Pred_Price": "예측 가격 ($)"}
            )
            fig_pred.add_trace(go.Scatter(
                x=[0, 20000], y=[0, 20000], mode="lines",
                line=dict(color="red", dash="dash"), name="이상적 예측선 (y = x)"
            ))
            fig_pred.update_layout(height=520, xaxis_range=[0, 20000], yaxis_range=[0, 21000])
            st.plotly_chart(fig_pred, use_container_width=True)
        else:
            st.dataframe(coef_table, use_container_width=True, hide_index=True, height=520)

    if eval_df is not None:
        st.subheader("잔차(Residual) 진단 및 오차 분포 (Test Set)")
        r_col1, r_col2 = st.columns(2)
        with r_col1:
            sample_res = eval_df.sample(min(2500, len(eval_df)), random_state=42)
            fig_res = px.scatter(
                sample_res, x="Pred_Log", y="Residual_Log", opacity=0.45,
                title="로그 스케일 잔차 산점도 (등분산성 확인)",
                labels={"Pred_Log": "예측 log(Price)", "Residual_Log": "잔차 (Actual - Predicted)"}
            )
            fig_res.add_hline(y=0, line_dash="dash", line_color="red")
            st.plotly_chart(fig_res, use_container_width=True)
        with r_col2:
            fig_hist = px.histogram(
                eval_df, x="Residual_Log", nbins=50,
                title="로그 스케일 잔차 분포 (정규성 확인)",
                labels={"Residual_Log": "로그 스케일 잔차"}
            )
            fig_hist.add_vline(x=0, line_dash="dash", line_color="red")
            st.plotly_chart(fig_hist, use_container_width=True)

elif page == "5. 다이아몬드 가격 예측 시뮬레이터":
    st.header("5. 실시간 다이아몬드 가격 예측 시뮬레이터")
    st.markdown("학습된 **양변 로그 변환 원-핫 인코딩 선형 회귀 모델**을 이용해 원하는 다이아몬드 스펙의 적정 시장 가격을 즉시 예측합니다.")

    s_col1, s_col2 = st.columns([1, 1.3])

    with s_col1:
        st.subheader("다이아몬드 4C 스펙 입력")
        carat_input = st.slider("1. 중량 (Carat)", min_value=0.20, max_value=5.00, value=1.00, step=0.01)
        cut_input = st.selectbox("2. 컷팅 등급 (Cut)", options=CUT_ORDER, index=4, format_func=lambda x: f"{x} — {CUT_DESC[x]}")
        color_input = st.selectbox("3. 색상 등급 (Color)", options=COLOR_ORDER, index=4, format_func=lambda x: f"{x} — {COLOR_DESC[x]}")
        clarity_input = st.selectbox("4. 투명도 등급 (Clarity)", options=CLARITY_ORDER, index=4, format_func=lambda x: f"{x} — {CLARITY_DESC[x]}")
        exchange_rate = st.number_input("적용 환율 (원/달러, 참고용)", min_value=1000, max_value=2000, value=1400, step=10)

    pred_usd, base_usd, effects = predict_single_diamond(carat_input, cut_input, color_input, clarity_input, metrics)
    pred_krw = pred_usd * exchange_rate

    with s_col2:
        st.subheader("예측 가격 산출 결과")
        r1, r2 = st.columns(2)
        r1.metric("예상 판매 가격 (USD)", f"${pred_usd:,.2f}", delta=f"동일 중량 최저등급 대비 +${pred_usd - base_usd:,.2f}")
        r2.metric("원화 환산 참고가 (KRW)", f"₩{pred_krw:,.0f}", delta=f"환율 {exchange_rate:,}원 기준", delta_color="off")

        st.markdown("#### 스펙별 가격 프리미엄 기여도 (최하 등급 Fair / J / I1 대비)")
        b1, b2, b3 = st.columns(3)
        b1.metric(f"컷팅 ({cut_input})", f"+{effects['cut_pct']:.2f}%")
        b2.metric(f"색상 ({color_input})", f"+{effects['color_pct']:.2f}%")
        b3.metric(f"투명도 ({clarity_input})", f"+{effects['clarity_pct']:.2f}%")

        carat_grid = np.linspace(0.2, 3.5, 100)
        grid_prices = [predict_single_diamond(c, cut_input, color_input, clarity_input, metrics)[0] for c in carat_grid]

        fig_sim = go.Figure()
        fig_sim.add_trace(go.Scatter(
            x=carat_grid, y=grid_prices, mode="lines",
            name=f"{cut_input} / {color_input} / {clarity_input} 가격 곡선",
            line=dict(color="#1f618d", width=3)
        ))
        fig_sim.add_trace(go.Scatter(
            x=[carat_input], y=[pred_usd], mode="markers+text",
            name="현재 선택 스펙",
            text=[f"${pred_usd:,.0f}"], textposition="top left",
            marker=dict(color="#e74c3c", size=12)
        ))
        fig_sim.update_layout(
            title=f"선택 등급({cut_input}, {color_input}, {clarity_input})의 캐럿별 가격 변화 곡선",
            xaxis_title="중량 (Carat)",
            yaxis_title="예측 가격 ($)",
            height=340
        )
        st.plotly_chart(fig_sim, use_container_width=True)
