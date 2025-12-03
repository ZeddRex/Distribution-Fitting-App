import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

st.set_page_config(page_title="Histogram Distribution Fitter", layout="wide")

st.title("📊 Histogram Distribution Fitter")
st.write("Fit statistical distributions to your data using SciPy.")


st.sidebar.header("📥 Data Input")

input_mode = st.sidebar.radio("Select input method:", ["Enter data manually", "Upload CSV"])

data = None

if input_mode == "Enter data manually":
    text = st.sidebar.text_area("Enter numbers separated by commas or spaces:")
    if text.strip():
        try:
            data = np.array([float(x) for x in text.replace(",", " ").split()])
        except:
            st.sidebar.error("Invalid numeric input.")

else:  
    uploaded = st.sidebar.file_uploader("Upload CSV", type=["csv"])
    if uploaded:
        df = pd.read_csv(uploaded)
        numeric_cols = df.select_dtypes(include=np.number).columns

        if len(numeric_cols) == 0:
            st.sidebar.error("No numeric columns found.")
        else:
            # Auto-select first numeric column
            data = df[numeric_cols[0]].dropna().values

if data is None:
    st.info("Please enter or upload data to begin.")
    st.stop()


with st.expander("🔍 Data Preview"):
    st.write("### Basic Statistics")
    st.write(pd.DataFrame({
        "Mean": [np.mean(data)],
        "Std": [np.std(data)],
        "Min": [np.min(data)],
        "Max": [np.max(data)],
        "Count": [len(data)]
    }))

    st.write("### Full Data Table")
    st.dataframe(pd.DataFrame(data, columns=["Value"]))


dist_list = {
    "Normal (Gaussian)": stats.norm,
    "Exponential": stats.expon,
    "Gamma": stats.gamma,
    "Weibull": stats.weibull_min,
    "Log-normal": stats.lognorm,
    "Beta": stats.beta,
    "Rayleigh": stats.rayleigh,
    "Chi-square": stats.chi2,
    "Uniform": stats.uniform,
    "Pareto": stats.pareto,
}

st.sidebar.header("⚙️ Distribution")
dist_name = st.sidebar.selectbox("Distribution:", list(dist_list.keys()))
dist_obj = dist_list[dist_name]

fit_mode = st.sidebar.radio("Fit Mode:", ["Auto Fit", "Manual Fit"])

x_curve = np.linspace(min(data), max(data), 400)
hist_y, hist_bins = np.histogram(data, bins="auto", density=True)
hist_x = (hist_bins[:-1] + hist_bins[1:]) / 2

if fit_mode == "Auto Fit":
    st.subheader("🔧 Automatic Fit")

    params = dist_obj.fit(data)

    pdf_curve = dist_obj.pdf(x_curve, *params)
    pdf_bins = dist_obj.pdf(hist_x, *params)

    mae = np.mean(np.abs(pdf_bins - hist_y))
    mse = np.mean((pdf_bins - hist_y)**2)
    max_err = np.max(np.abs(pdf_bins - hist_y))

    colA, colB = st.columns([2, 1])

    with colA:
        fig, ax = plt.subplots()
        ax.hist(data, bins="auto", density=True, alpha=0.6)
        ax.plot(x_curve, pdf_curve, "r-", lw=2, label=dist_name)
        ax.legend()
        st.pyplot(fig)

    with colB:
        st.write("### Parameters")
        param_names = dist_obj.shapes.split(", ") if dist_obj.shapes else []
        param_names += ["loc", "scale"]

        for name, val in zip(param_names, params):
            st.write(f"**{name}** = {val:.5f}")

        st.write("---")
        st.write(f"**MAE:** {mae:.6f}")
        st.write(f"**MSE:** {mse:.6f}")
        st.write(f"**Max Error:** {max_err:.6f}")


else:
    st.subheader("🛠️ Manual Fit")

    init_params = dist_obj.fit(data)
    num_params = len(init_params)
    manual_params = []

    st.write("Adjust parameters:")

    for i in range(num_params):
        p = init_params[i]

        if abs(p) < 1e-8: 
            min_val = -5
            max_val = 5
        else:
            min_val = p - abs(p) * 2
            max_val = p + abs(p) * 2

        if min_val == max_val:
            min_val -= 1
            max_val += 1

        if min_val > max_val:
            min_val, max_val = max_val, min_val

        step = (max_val - min_val) / 200

        manual_params.append(
            st.slider(
                f"Param {i+1}",
                min_value=float(min_val),
                max_value=float(max_val),
                value=float(p),
                step=float(step),
            )
        )

    pdf_curve_m = dist_obj.pdf(x_curve, *manual_params)
    pdf_bins_m = dist_obj.pdf(hist_x, *manual_params)

    mae_m = np.mean(np.abs(pdf_bins_m - hist_y))
    mse_m = np.mean((pdf_bins_m - hist_y)**2)
    max_err_m = np.max(np.abs(pdf_bins_m - hist_y))

    colC, colD = st.columns([2, 1])

    with colC:
        fig2, ax2 = plt.subplots()
        ax2.hist(data, bins="auto", density=True, alpha=0.6)
        ax2.plot(x_curve, pdf_curve_m, "g-", lw=2)
        st.pyplot(fig2)

    with colD:
        st.write("### Manual Parameters")
        for i, val in enumerate(manual_params):
            st.write(f"Param {i+1}: {val:.5f}")

        st.write("---")
        st.write(f"**MAE:** {mae_m:.6f}")
        st.write(f"**MSE:** {mse_m:.6f}")
        st.write(f"**Max Error:** {max_err_m:.6f}")

with st.expander("📈 Summary Statistics"):
    st.write("### Distribution Summary Statistics")

    summary_stats = {
        "Mean": np.mean(data),
        "Median": np.median(data),
        "Std Dev": np.std(data),
        "Variance": np.var(data),
        "Skewness": stats.skew(data),
        "Kurtosis": stats.kurtosis(data),
        "Min": np.min(data),
        "25% (Q1)": np.percentile(data, 25),
        "50% (Median)": np.percentile(data, 50),
        "75% (Q3)": np.percentile(data, 75),
        "Max": np.max(data),
        "Count": len(data),
        "Range": np.max(data) - np.min(data),
        "IQR": np.percentile(data, 75) - np.percentile(data, 25)
    }

    st.dataframe(pd.DataFrame(summary_stats, index=["Value"]).T)