import os
import re
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt


@st.cache_data
def load_data():
    base_dir = os.path.dirname(__file__)
    data_path = os.path.join(
        base_dir,
        "..",
        "data",
        "time_series_covid19_confirmed_global.csv"
    )

    df = pd.read_csv(data_path)

    # Filter US
    df_country = df[df["Country_Region"] == "US"]

    # 🔑 Ambil HANYA kolom yang benar-benar tanggal (format m/d/yy)
    date_cols = [
        col for col in df_country.columns
        if re.match(r"\d+/\d+/\d+", col)
    ]

    confirmed = df_country[date_cols].sum()

    df_long = confirmed.reset_index()
    df_long.columns = ["Date", "Confirmed"]

    df_long["Date"] = pd.to_datetime(df_long["Date"])

    return df_long


df_long = load_data()

# ===============================
# SIR MODEL
# ===============================
def sir_model(y, beta, gamma):
    S, I, R = y
    dSdt = -beta * S * I
    dIdt = beta * S * I - gamma * I
    dRdt = gamma * I
    return np.array([dSdt, dIdt, dRdt])

def rk4_step(func, y, beta, gamma, dt):
    k1 = func(y, beta, gamma)
    k2 = func(y + 0.5 * dt * k1, beta, gamma)
    k3 = func(y + 0.5 * dt * k2, beta, gamma)
    k4 = func(y + dt * k3, beta, gamma)
    return y + (dt / 6) * (k1 + 2*k2 + 2*k3 + k4)

def simulate_sir(beta, gamma, S0, I0, R0, days):
    y = np.array([S0, I0, R0])
    S_sim, I_sim, R_sim = [], [], []

    for _ in range(days):
        S_sim.append(y[0])
        I_sim.append(y[1])
        R_sim.append(y[2])
        y = rk4_step(sir_model, y, beta, gamma, 1)

    return np.array(S_sim), np.array(I_sim), np.array(R_sim)

# ===============================
# STREAMLIT UI
# ===============================
st.set_page_config(
    page_title="Simulasi SIR COVID-19",
    layout="centered"
)

st.title("📊 Simulasi Model SIR COVID-19 di US")
st.markdown(
    """
    Aplikasi ini menampilkan simulasi **model epidemi SIR**
    menggunakan **metode numerik Runge-Kutta orde 4 (RK4)**  
    berdasarkan data kasus COVID-19 di US.
    """
)
st.divider()


st.sidebar.header("⚙️ Parameter Model")

beta = st.sidebar.slider(
    "β (Transmission Rate)",
    min_value=0.05,
    max_value=1.0,
    value=0.3,
    step=0.05
)

gamma = st.sidebar.slider(
    "γ (Recovery Rate)",
    min_value=0.05,
    max_value=1.0,
    value=0.1,
    step=0.05
)

st.sidebar.markdown("---")
st.sidebar.info(
    """
    **β**: Laju penularan  
    **γ**: Laju kesembuhan  
    """
)



# ===============================
# INITIAL CONDITIONS
# ===============================
N = 1_000_000
I_data = df_long['Confirmed'].values
S0 = N - I_data[0]
I0 = I_data[0]
R0 = 0

days = len(df_long)

# ===============================
# SIMULATION
# ===============================
S_sim, I_sim, R_sim = simulate_sir(
    beta, gamma,
    S0, I0, R0,
    days
)

# ===============================
# VISUALIZATION
# ===============================
st.subheader("📈 Hasil Simulasi Model SIR")

fig, ax = plt.subplots(figsize=(8, 5))

ax.plot(S_sim, label="Susceptible (S)", linewidth=2)
ax.plot(I_sim, label="Infected (I)", linewidth=2)
ax.plot(R_sim, label="Recovered (R)", linewidth=2)

ax.set_xlabel("Waktu (hari)")
ax.set_ylabel("Jumlah Populasi")
ax.set_title("Simulasi Dinamika Penyebaran COVID-19")
ax.legend()
ax.grid(True)

st.pyplot(fig)

st.markdown("### 🧠 Interpretasi Hasil")

st.markdown(
    f"""
    - Dengan nilai **β = {beta}**, laju penularan menunjukkan seberapa cepat penyakit menyebar.
    - Nilai **γ = {gamma}** menunjukkan kecepatan pemulihan individu terinfeksi.
    - Puncak kurva **Infected (I)** menunjukkan beban maksimum kasus aktif.
    - Model ini membantu memahami pola penyebaran penyakit secara matematis.
    """
)
