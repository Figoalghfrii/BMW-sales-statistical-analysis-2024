from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
import streamlit as st
from scipy.stats import chi2, chi2_contingency, f, f_oneway


DATA_PATH = Path("data/bmw_salesData_2024.xlsx")
ALPHA = 0.05
NUMERIC_COLUMNS = ["Sales_Volume", "Price_USD", "Mileage_KM"]


st.set_page_config(page_title="BMW Sales Analysis 2024", page_icon="B", layout="wide")
sns.set_theme(style="whitegrid")


@st.cache_data
def load_data():
    if not DATA_PATH.exists():
        st.error(f"Dataset tidak ditemukan: {DATA_PATH}")
        st.stop()

    sheets = pd.read_excel(DATA_PATH, sheet_name=None, engine="openpyxl")
    cleaned = {}
    for name, df in sheets.items():
        df = df.loc[:, ~df.columns.astype(str).str.startswith("Unnamed")].copy()
        df.columns = [str(column).strip() for column in df.columns]
        cleaned[name] = df
    return cleaned


def get_sheet(sheets, name):
    if name not in sheets:
        st.error(f"Sheet '{name}' tidak ditemukan. Sheet tersedia: {', '.join(sheets.keys())}")
        st.stop()
    return sheets[name].copy()


def format_number(value):
    if pd.isna(value):
        return "-"
    return f"{value:,.2f}"


def p_value_text(value):
    return "< 0.001" if value < 0.001 else f"{value:.4f}"


def numeric_data(df):
    data = df[NUMERIC_COLUMNS].copy()
    for column in NUMERIC_COLUMNS:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    return data.dropna()


def validate_columns(df, required, sheet_name=""):
    missing = [c for c in required if c not in df.columns]
    if missing:
        st.error(f"Kolom tidak ditemukan di sheet '{sheet_name}': {', '.join(missing)}")
        st.stop()


def count_chart(df, column, title):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    order = df[column].value_counts().index
    sns.countplot(data=df, y=column, order=order, ax=ax, color="#6a9fb5")
    ax.set_title(title)
    ax.set_xlabel("Jumlah")
    ax.set_ylabel(column)
    fig.tight_layout()
    return fig


def hist_chart(df, column, title):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.histplot(pd.to_numeric(df[column], errors="coerce").dropna(), bins=30, kde=True, ax=ax, color="#397367")
    ax.set_title(title)
    ax.set_xlabel(column)
    ax.set_ylabel("Frekuensi")
    fig.tight_layout()
    return fig


def filter_data(df):
    st.sidebar.header("Filter Data")
    region = st.sidebar.multiselect("Region", sorted(df["Region"].dropna().unique()))
    model = st.sidebar.multiselect("Model", sorted(df["Model"].dropna().unique()))
    classification = st.sidebar.multiselect(
        "Sales Classification",
        sorted(df["Sales_Classification"].dropna().unique()),
    )

    result = df.copy()
    if region:
        result = result[result["Region"].isin(region)]
    if model:
        result = result[result["Model"].isin(model)]
    if classification:
        result = result[result["Sales_Classification"].isin(classification)]
    return result


def chi_square_analysis(df):
    if {"Region", "Low", "High"}.issubset(df.columns):
        table = df.set_index("Region")[["Low", "High"]]
    else:
        table = pd.crosstab(df["Region"], df["Sales_Classification"])

    table = table.apply(pd.to_numeric, errors="coerce").fillna(0)
    stat, p_value, dof, expected = chi2_contingency(table)
    critical = chi2.ppf(1 - ALPHA, dof)
    decision = "Tolak H0" if p_value < ALPHA else "Gagal menolak H0"
    expected = pd.DataFrame(expected, index=table.index, columns=table.columns)
    return table, expected, stat, critical, p_value, dof, decision


def anova_analysis(source_df):
    if {"Region", "Sales_Volume"}.issubset(source_df.columns):
        data = source_df[["Region", "Sales_Volume"]].copy()
    else:
        data = source_df.melt(var_name="Region", value_name="Sales_Volume")

    data["Sales_Volume"] = pd.to_numeric(data["Sales_Volume"], errors="coerce")
    data = data.dropna()
    groups = [group["Sales_Volume"].to_numpy() for _, group in data.groupby("Region")]

    if len(groups) < 2:
        st.warning("Dibutuhkan minimal 2 grup Region untuk ANOVA.")
        return data, float("nan"), float("nan"), float("nan"), 0, 0, "Data tidak cukup"

    stat, p_value = f_oneway(*groups)
    df_between = data["Region"].nunique() - 1
    df_within = len(data) - data["Region"].nunique()
    critical = f.ppf(1 - ALPHA, df_between, df_within)
    decision = "Tolak H0" if p_value < ALPHA else "Gagal menolak H0"
    return data, stat, critical, p_value, df_between, df_within, decision


def f_chart(f_stat, f_critical, df_between, df_within):
    x_max = max(f_critical * 2.5, f_stat * 1.25, 5)
    x = pd.Series([i * x_max / 500 for i in range(1, 501)])
    y = f.pdf(x, df_between, df_within)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(x, y, color="#244f77", label="Distribusi F")
    ax.axvline(f_critical, color="#d64f45", linestyle="--", label="F tabel")
    ax.axvline(f_stat, color="#2d8f5f", label="F hitung")
    ax.fill_between(x, y, where=x >= f_critical, color="#d64f45", alpha=0.25)
    ax.set_title("Kurva Distribusi F")
    ax.set_xlabel("Nilai F")
    ax.set_ylabel("Densitas")
    ax.legend()
    fig.tight_layout()
    return fig


def regression_data(df):
    data = df[["Price_USD", "Mileage_KM", "Sales_Volume"]].copy()
    for column in data.columns:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    return data.dropna()


def fit_regression(df):
    data = regression_data(df)
    x_simple = sm.add_constant(data[["Price_USD"]])
    x_multiple = sm.add_constant(data[["Price_USD", "Mileage_KM"]])
    y = data["Sales_Volume"]
    return data, sm.OLS(y, x_simple).fit(), sm.OLS(y, x_multiple).fit()


def regression_chart(data, model):
    ordered = data.sort_values("Price_USD")
    prediction = model.predict(sm.add_constant(ordered[["Price_USD"]]))

    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.scatterplot(data=data, x="Price_USD", y="Sales_Volume", ax=ax, color="#2f6f9f", alpha=0.75)
    ax.plot(ordered["Price_USD"], prediction, color="#c94f4f", linewidth=2)
    ax.set_title("Regresi Price_USD terhadap Sales_Volume")
    fig.tight_layout()
    return fig


sheets = load_data()
full_data = get_sheet(sheets, "FullData")
validate_columns(full_data, ["Region", "Model", "Sales_Classification", *NUMERIC_COLUMNS], "FullData")
chi_data = get_sheet(sheets, "Chi_Square")
anova_data = get_sheet(sheets, "Anova")
regression_sheet = get_sheet(sheets, "Regresi dan Korelasi")
filtered_data = filter_data(full_data)

st.title("BMW Sales Analysis 2024")
st.write("Dashboard sederhana untuk analisis statistik data penjualan BMW tahun 2024.")
st.divider()

tab1, tab2, tab3 = st.tabs(["Ringkasan Data", "Uji Statistik", "Korelasi & Regresi"])

with tab1:
    st.header("Ringkasan Data")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Jumlah Data", f"{len(filtered_data):,}")
    col2.metric("Jumlah Region", filtered_data["Region"].nunique())
    col3.metric("Rata-rata Sales", format_number(filtered_data["Sales_Volume"].mean()))
    col4.metric("Rata-rata Harga", format_number(filtered_data["Price_USD"].mean()))

    st.subheader("Preview Dataset")
    st.dataframe(filtered_data.head(100), use_container_width=True)

    st.subheader("Statistik Deskriptif")
    st.dataframe(numeric_data(filtered_data).describe().T, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        fig = count_chart(filtered_data, "Region", "Distribusi Region")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        fig = count_chart(filtered_data, "Sales_Classification", "Distribusi Klasifikasi")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
    with col2:
        fig = hist_chart(filtered_data, "Sales_Volume", "Distribusi Sales Volume")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        fig = count_chart(filtered_data, "Model", "Distribusi Model")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

with tab2:
    st.header("Uji Statistik")

    st.subheader("Uji Chi-Square")
    table, expected, chi_stat, chi_critical, chi_p, dof, chi_decision = chi_square_analysis(chi_data)
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Chi-square Hitung", f"{chi_stat:.4f}")
    col2.metric("Chi-square Tabel", f"{chi_critical:.4f}")
    col3.metric("P-value", p_value_text(chi_p))
    col4.metric("Keputusan", chi_decision)

    col1, col2 = st.columns(2)
    with col1:
        st.write("Tabel Kontingensi")
        st.dataframe(table, use_container_width=True)
    with col2:
        st.write("Expected Frequency")
        st.dataframe(expected, use_container_width=True)

    if chi_p < ALPHA:
        st.success("Terdapat hubungan signifikan antara Region dan Sales_Classification.")
    else:
        st.info("Belum terdapat bukti hubungan signifikan antara Region dan Sales_Classification.")

    st.divider()

    st.subheader("ANOVA")
    anova_long, f_stat, f_critical, anova_p, df_between, df_within, anova_decision = anova_analysis(anova_data)
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("F Hitung", f"{f_stat:.4f}")
    col2.metric("F Tabel", f"{f_critical:.4f}")
    col3.metric("P-value", p_value_text(anova_p))
    col4.metric("Keputusan", anova_decision)

    fig = f_chart(f_stat, f_critical, df_between, df_within)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
    if anova_p < ALPHA:
        st.success("Terdapat perbedaan rata-rata Sales_Volume yang signifikan antar Region.")
    else:
        st.info("Belum terdapat bukti perbedaan rata-rata Sales_Volume yang signifikan antar Region.")

with tab3:
    st.header("Korelasi dan Regresi")

    data, simple_model, multiple_model = fit_regression(regression_sheet)
    corr = data.corr()

    st.subheader("Korelasi")
    col1, col2 = st.columns(2)
    with col1:
        st.dataframe(corr, use_container_width=True)
    with col2:
        fig, ax = plt.subplots(figsize=(7, 5))
        sns.heatmap(corr, annot=True, cmap="vlag", center=0, fmt=".3f", ax=ax)
        ax.set_title("Heatmap Korelasi")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    st.write(f"Korelasi Price_USD dan Sales_Volume: {corr.loc['Price_USD', 'Sales_Volume']:.4f}")
    st.write(f"Korelasi Mileage_KM dan Sales_Volume: {corr.loc['Mileage_KM', 'Sales_Volume']:.4f}")

    st.divider()

    st.subheader("Regresi")
    col1, col2, col3 = st.columns(3)
    col1.metric("R-squared Sederhana", f"{simple_model.rsquared:.4f}")
    col2.metric("R-squared Berganda", f"{multiple_model.rsquared:.4f}")
    col3.metric("Adjusted R-squared", f"{multiple_model.rsquared_adj:.4f}")

    st.write(
        "Sales_Volume = "
        f"{simple_model.params['const']:.4f} + "
        f"({simple_model.params['Price_USD']:.6f} x Price_USD)"
    )
    fig = regression_chart(data, simple_model)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    with st.expander("Detail Koefisien Regresi Berganda"):
        summary = pd.DataFrame(
            {
                "Koefisien": multiple_model.params,
                "P-value": multiple_model.pvalues,
                "Std Error": multiple_model.bse,
                "t-stat": multiple_model.tvalues,
            }
        )
        st.dataframe(summary, use_container_width=True)
