import os

import pandas as pd
import plotly.express as px
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "삼성닷컴_테스트.csv")
GEMINI_MODEL = "gemini-3.5-flash"

st.set_page_config(page_title="삼성닷컴 냉장고 대시보드", page_icon="🧊", layout="wide")


@st.cache_data
def load_data(path: str, mtime: float) -> pd.DataFrame:
    # mtime 은 캐시 키 용도: 파일이 수정되면 값이 바뀌어 캐시가 갱신된다.
    try:
        df = pd.read_csv(path, encoding="utf-8-sig")
    except UnicodeDecodeError:
        df = pd.read_csv(path, encoding="cp949")

    df["별점"] = pd.to_numeric(df["별점"], errors="coerce")
    df["리뷰"] = pd.to_numeric(df["리뷰"], errors="coerce").fillna(0).astype(int)
    df["가격"] = pd.to_numeric(df["가격"], errors="coerce")
    df["용량"] = pd.to_numeric(df["용량"], errors="coerce")
    df["가격표기방식"] = df["가격표기방식"].fillna("가격 미표기")
    df["가격유무"] = df["가격"].notna().map({True: "가격 있음", False: "가격 없음"})
    df["용량구간"] = pd.cut(
        df["용량"],
        bins=[0, 400, 500, 600, 700, 800, 2000],
        labels=["~400L", "401~500L", "501~600L", "601~700L", "701~800L", "801L~"],
    )
    return df


if not os.path.exists(CSV_PATH):
    st.error(f"데이터 파일을 찾을 수 없습니다: {CSV_PATH}")
    st.stop()

df = load_data(CSV_PATH, os.path.getmtime(CSV_PATH))

# ---------------- 사이드바 필터 ----------------
st.sidebar.header("필터")
keyword = st.sidebar.text_input("상품명 / 모델명 검색")

cap_min, cap_max = int(df["용량"].min()), int(df["용량"].max())
cap_range = st.sidebar.slider("용량 (L)", cap_min, cap_max, (cap_min, cap_max))

rating_range = st.sidebar.slider("별점", 0.0, 5.0, (0.0, 5.0), step=0.1)

price_opt = st.sidebar.multiselect(
    "가격 유무", ["가격 있음", "가격 없음"], default=["가격 있음", "가격 없음"]
)

products = sorted(df["상품명"].unique())
sel_products = st.sidebar.multiselect("상품 선택 (비우면 전체)", products)

st.sidebar.caption(
    f"데이터 파일 수정 시각: "
    f"{pd.Timestamp(os.path.getmtime(CSV_PATH), unit='s', tz='UTC').tz_convert('Asia/Seoul'):%Y-%m-%d %H:%M}"
)

f = df[
    df["용량"].between(*cap_range)
    & df["별점"].between(*rating_range)
    & df["가격유무"].isin(price_opt)
]
if keyword:
    f = f[
        f["상품명"].str.contains(keyword, case=False, na=False, regex=False)
        | f["모델명"].str.contains(keyword, case=False, na=False, regex=False)
    ]
if sel_products:
    f = f[f["상품명"].isin(sel_products)]

# ---------------- 헤더 & KPI ----------------
st.title("🧊 삼성닷컴 냉장고 모니터링 대시보드")
st.caption(
    f"대분류: {', '.join(df['대분류'].unique())} · 소분류: {', '.join(df['소분류'].unique())} "
    f"· 전체 {len(df)}개 모델 중 {len(f)}개 표시"
)

if f.empty:
    st.warning("필터 조건에 맞는 데이터가 없습니다.")
    st.stop()

# 리뷰/별점은 상품 단위로 동일하게 붙어 있으므로 상품명 기준으로 중복 제거해 집계
prod = f.drop_duplicates("상품명")
priced = f[f["가격"].notna()]

c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("모델 수", f"{len(f):,}")
c2.metric("상품 수", f"{f['상품명'].nunique():,}")
c3.metric("가격 표기율", f"{len(priced) / len(f):.0%}")
c4.metric("평균 가격", f"{priced['가격'].mean():,.0f}원" if len(priced) else "-")
rated = prod[prod["리뷰"] > 0]
c5.metric("평균 별점", f"{rated['별점'].mean():.2f}" if len(rated) else "-")
c6.metric("총 리뷰 수", f"{prod['리뷰'].sum():,}")

st.divider()

# ---------------- 탭 ----------------
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["💰 가격", "⭐ 리뷰·별점", "🎨 옵션·용량", "📋 데이터", "🤖 AI 챗봇"]
)

with tab1:
    if priced.empty:
        st.info("선택한 조건에 가격 정보가 있는 모델이 없습니다.")
    else:
        l, r = st.columns(2)
        with l:
            fig = px.scatter(
                priced,
                x="용량",
                y="가격",
                color="상품명",
                hover_data=["모델명", "옵션", "별점", "리뷰"],
                title="용량 대비 가격",
            )
            fig.update_layout(showlegend=False, yaxis_tickformat=",")
            st.plotly_chart(fig, width="stretch")
        with r:
            fig = px.histogram(priced, x="가격", nbins=20, title="가격 분포")
            fig.update_layout(xaxis_tickformat=",", bargap=0.05)
            st.plotly_chart(fig, width="stretch")

        by_prod = (
            priced.groupby("상품명")
            .agg(최저가=("가격", "min"), 최고가=("가격", "max"), 모델수=("모델명", "count"))
            .sort_values("최저가", ascending=False)
            .reset_index()
        )
        fig = px.bar(
            by_prod,
            x="최저가",
            y="상품명",
            orientation="h",
            hover_data=["최고가", "모델수"],
            title="상품별 최저가",
        )
        fig.update_layout(height=max(400, 28 * len(by_prod)), xaxis_tickformat=",", yaxis_title=None)
        st.plotly_chart(fig, width="stretch")

    ratio = f["가격유무"].value_counts().reset_index()
    ratio.columns = ["가격유무", "모델수"]
    fig = px.pie(ratio, names="가격유무", values="모델수", hole=0.5, title="가격 표기 여부")
    st.plotly_chart(fig, width="stretch")

with tab2:
    l, r = st.columns(2)
    with l:
        top_n = st.slider("리뷰 상위 N개 상품", 5, max(5, len(prod)), min(15, max(5, len(prod))))
        top = prod.nlargest(top_n, "리뷰").sort_values("리뷰")
        fig = px.bar(
            top, x="리뷰", y="상품명", orientation="h", color="별점",
            color_continuous_scale="Blues", title=f"리뷰 수 상위 {top_n}개 상품",
        )
        fig.update_layout(height=max(400, 28 * len(top)), yaxis_title=None)
        st.plotly_chart(fig, width="stretch")
    with r:
        fig = px.scatter(
            prod[prod["리뷰"] > 0], x="리뷰", y="별점", size="용량",
            hover_name="상품명", title="리뷰 수 vs 별점 (리뷰 있는 상품)",
        )
        st.plotly_chart(fig, width="stretch")
        no_review = prod[prod["리뷰"] == 0]
        if len(no_review):
            st.caption(f"리뷰 0건 상품 {len(no_review)}개 (별점 0 표기)")
            st.dataframe(no_review[["상품명", "용량"]], hide_index=True, width="stretch")

with tab3:
    l, r = st.columns(2)
    with l:
        opt = f["옵션"].value_counts().head(20).sort_values().reset_index()
        opt.columns = ["옵션", "모델수"]
        fig = px.bar(opt, x="모델수", y="옵션", orientation="h", title="옵션(색상)별 모델 수 Top 20")
        fig.update_layout(height=600, yaxis_title=None)
        st.plotly_chart(fig, width="stretch")
    with r:
        cap = (
            f.groupby("용량구간", observed=False)
            .agg(모델수=("모델명", "count"), 평균가격=("가격", "mean"))
            .reset_index()
        )
        fig = px.bar(cap, x="용량구간", y="모델수", text="모델수", title="용량 구간별 모델 수")
        st.plotly_chart(fig, width="stretch")
        fig = px.bar(
            cap.dropna(subset=["평균가격"]), x="용량구간", y="평균가격",
            title="용량 구간별 평균 가격 (가격 있는 모델)",
        )
        fig.update_layout(yaxis_tickformat=",")
        st.plotly_chart(fig, width="stretch")

with tab4:
    show_cols = ["상품명", "모델명", "옵션", "용량", "가격", "가격표기방식", "별점", "리뷰"]
    st.dataframe(
        f[show_cols],
        hide_index=True,
        width="stretch",
        column_config={
            "가격": st.column_config.NumberColumn(format="%d원"),
            "용량": st.column_config.NumberColumn(format="%dL"),
        },
    )
    st.download_button(
        "필터 결과 CSV 다운로드",
        f[show_cols].to_csv(index=False).encode("utf-8-sig"),
        file_name="삼성닷컴_필터결과.csv",
        mime="text/csv",
    )


# ---------------- Gemini 챗봇 ----------------
def get_api_key():
    try:
        key = st.secrets.get("GEMINI_API_KEY")
    except Exception:  # secrets.toml 이 없을 때
        key = None
    return key or os.environ.get("GEMINI_API_KEY")


@st.cache_resource
def get_client(api_key: str):
    from google import genai

    return genai.Client(api_key=api_key)


def build_system_prompt(data: pd.DataFrame) -> str:
    cols = ["상품명", "모델명", "옵션", "용량", "가격", "가격표기방식", "별점", "리뷰"]
    return (
        "너는 삼성닷컴 냉장고(Bespoke AI) 상품 데이터를 분석해 주는 한국어 어시스턴트다.\n"
        "아래 CSV 는 사용자가 대시보드에서 현재 필터링한 데이터다. 반드시 이 데이터에 근거해 답하고, "
        "데이터에 없는 내용은 모른다고 말하라. 숫자는 천 단위 쉼표를 쓰고 가격 단위는 원이다.\n"
        "참고: 가격이 비어 있으면 사이트에 가격이 표기되지 않은 모델이다. 리뷰·별점은 상품 단위 값이라 "
        "같은 상품의 모델(색상 옵션)들에 동일하게 붙어 있으므로, 리뷰 합계는 상품명 기준으로 중복 제거해 계산하라. "
        "리뷰가 0건인 상품의 별점 0 은 평점이 없다는 뜻이다.\n"
        "답변은 간결하게, 필요하면 마크다운 표를 사용하라.\n\n"
        f"[데이터: {len(data)}행]\n{data[cols].to_csv(index=False)}"
    )


with tab5:
    api_key = get_api_key()
    if not api_key:
        st.warning(
            "Gemini API 키가 설정되지 않았습니다. 로컬은 `.streamlit/secrets.toml`, "
            "Streamlit Cloud 는 앱 설정 → Secrets 에 `GEMINI_API_KEY = \"...\"` 를 추가하세요."
        )
    else:
        head_l, head_r = st.columns([5, 1])
        head_l.caption(f"현재 필터된 {len(f)}개 모델 데이터를 기반으로 답변합니다 · 모델: {GEMINI_MODEL}")
        if head_r.button("대화 초기화", width="stretch"):
            st.session_state.chat = []

        if "chat" not in st.session_state:
            st.session_state.chat = []

        chat_box = st.container(height=520)
        with chat_box:
            if not st.session_state.chat:
                st.info(
                    "예시 질문\n"
                    "- 가장 저렴한 냉장고 5개 알려줘\n"
                    "- 600L 이상 중 리뷰가 가장 많은 상품은?\n"
                    "- 색상 옵션이 가장 많은 상품은?"
                )
            for msg in st.session_state.chat:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])

        if prompt := st.chat_input("데이터에 대해 질문하세요"):
            st.session_state.chat.append({"role": "user", "content": prompt})
            with chat_box:
                with st.chat_message("user"):
                    st.markdown(prompt)
                with st.chat_message("assistant"):
                    from google.genai import types

                    contents = [
                        types.Content(
                            role="user" if m["role"] == "user" else "model",
                            parts=[types.Part(text=m["content"])],
                        )
                        for m in st.session_state.chat
                    ]
                    try:
                        stream = get_client(api_key).models.generate_content_stream(
                            model=GEMINI_MODEL,
                            contents=contents,
                            config=types.GenerateContentConfig(
                                system_instruction=build_system_prompt(f)
                            ),
                        )
                        answer = st.write_stream(chunk.text or "" for chunk in stream)
                    except Exception as e:
                        answer = f"⚠️ Gemini 호출 중 오류가 발생했습니다: {type(e).__name__}"
                        st.error(answer)
            st.session_state.chat.append({"role": "assistant", "content": answer})
