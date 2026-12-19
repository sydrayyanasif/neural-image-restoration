import pandas as pd
import streamlit as st

st.set_page_config(page_title="Restoring detail at 2×", layout="wide")
st.caption("EXPERIMENT  /  04     •     NEURAL-IMAGE-RESTORATION")
st.title("Restoring detail at 2×")
df = pd.read_csv("scores.csv")
st.caption("Grayscale 2× reconstruction on unseen source images.")
st.image("comparison.png")
metric = st.selectbox("Metric", list(df.columns[2:]), index=0)
st.line_chart(df.pivot(index="sample", columns="model", values=metric))
st.dataframe(df.groupby("model")[metric].describe())

from inference import show

show()
