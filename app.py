import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

st.set_page_config(page_title="ECG Arrhythmia Classifier", layout="wide")
st.title("ECG Arrhythmia Classification (ML + Deep Learning)")

CLASS_NAMES = {
    0: "0: Normal (N)",
    1: "1: Supraventricular Ectopic (S)",
    2: "2: Ventricular Ectopic (V)",
    3: "3: Fusion (F)",
    4: "4: Unknown / Paced (Q)",
}


def label_name(c: int) -> str:
    return CLASS_NAMES.get(int(c), f"Class {int(c)}")


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class CNN1D(nn.Module):
    def __init__(self, out_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(64, out_dim),
        )

    def forward(self, x):
        return self.net(x)


class BiLSTMNet(nn.Module):
    def __init__(self, out_dim):
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=64, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(128, out_dim)

    def forward(self, x):
        out, _ = self.lstm(x.permute(0, 2, 1))
        return self.fc(out[:, -1, :])


@st.cache_resource
def load_assets():
    scaler = joblib.load("scaler.joblib")
    with open("meta.json", "r", encoding="utf-8") as f:
        num_classes = json.load(f)["num_classes"]

    sk_models = {
        "XGBoost": joblib.load("XGBoost.joblib"),
        "RandomForest": joblib.load("RandomForest.joblib"),
        "KNN": joblib.load("KNN.joblib"),
    }

    cnn = CNN1D(num_classes).to(device)
    cnn.load_state_dict(torch.load("CNN1D.pt", map_location=device))
    cnn.eval()

    bilstm = BiLSTMNet(num_classes).to(device)
    bilstm.load_state_dict(torch.load("BiLSTM.pt", map_location=device))
    bilstm.eval()

    dl_models = {"CNN1D": cnn, "BiLSTM": bilstm}
    return scaler, num_classes, sk_models, dl_models


def predict_beat(model_name, beat_raw, scaler, sk_models, dl_models):
    x_sc = scaler.transform(beat_raw.reshape(1, -1)).astype(np.float32)
    if model_name in sk_models:
        return int(sk_models[model_name].predict(x_sc)[0])
    net = dl_models[model_name]
    t = torch.tensor(x_sc, dtype=torch.float32).unsqueeze(1).to(device)
    with torch.no_grad():
        return int(net(t).argmax(dim=1).item())


# 1. جدول مقارنة النماذج
st.subheader("1. Models Benchmark")
try:
    st.dataframe(pd.read_csv("benchmark_results.csv"), use_container_width=True)
except FileNotFoundError:
    st.warning("شغّل train_models.py أولاً لتوليد benchmark_results.csv")

# 2. التنبؤ الفوري على نبضة
st.subheader("2. Live Beat Prediction")
scaler, num_classes, sk_models, dl_models = load_assets()
all_model_names = ["XGBoost", "RandomForest", "KNN", "CNN1D", "BiLSTM"]
model_choice = st.selectbox("اختر النموذج:", all_model_names, key="pred_model_sel")

is_synthetic = False
try:
    df = pd.read_csv("mitbih_test.csv", header=None)
    X = df.iloc[:, :-1].values.astype(np.float32)
    y = df.iloc[:, -1].values.astype(np.int64)
except FileNotFoundError:
    try:
        df = pd.read_csv("sample_retrain.csv", header=None)
        X = df.iloc[:, :-1].values.astype(np.float32)
        y = df.iloc[:, -1].values.astype(np.int64)
        st.caption(f"يتم العرض من ملف العينة المرفوع على السحابة (sample_retrain.csv — {len(X)} نبضة).")
    except FileNotFoundError:
        is_synthetic = True
        st.info(
            "ملف mitbih_test.csv غير مرفوع على السحابة؛ يتم عرض عينة تجريبية مؤقتة في التنبؤ الفوري. "
            "ارفع ملف sample_retrain.csv إلى المستودع لعرض نبضات حقيقية، أو ارفع ملف CSV في قسم إعادة التدريب (رقم 3)."
        )
        rng = np.random.default_rng(42)
        X = rng.normal(0.2, 0.15, size=(50, 187)).astype(np.float32)
        y = rng.integers(0, num_classes, size=50).astype(np.int64)

idx = st.slider("اختر رقم النبضة (Beat Index):", 0, len(X) - 1, 0, key="beat_idx_slider")
beat = X[idx]
true_cls = int(y[idx])
pred_cls = predict_beat(model_choice, beat, scaler, sk_models, dl_models)

plot_col, info_col = st.columns([2.2, 1])
with plot_col:
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    ax.plot(beat, linewidth=1.6)
    ax.set_title(f"Beat #{idx} | True: {label_name(true_cls)} | Pred: {label_name(pred_cls)}", fontsize=10)
    ax.set_xlabel("Sample")
    ax.set_ylabel("Amplitude")
    ax.grid(True, linestyle="--", alpha=0.35)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

with info_col:
    st.markdown("**الفئة الحقيقية (True Class)**")
    st.info(label_name(true_cls))

    st.markdown("**الفئة المتوقعة (Predicted Class)**")
    if pred_cls == true_cls:
        st.success(label_name(pred_cls))
    else:
        st.warning(label_name(pred_cls))

    if is_synthetic:
        st.caption("ملاحظة: العينة الحالية تجريبية مولّدة عشوائياً على السحابة.")

# 3. إعادة تدريب متوازنة عشوائية أو من ملف CSV
st.subheader("3. Retraining on Random / Uploaded Data")
retrain_model = st.selectbox("النموذج المراد إعادة تدريبه:", all_model_names, key="retrain_sel")
uploaded_csv = st.file_uploader("رفع ملف CSV جديد لإعادة التدريب (نفس تنسيق mitbih_test.csv):", type=["csv"], key="retrain_csv_uploader")
n_samples = st.slider("عدد العينات العشوائية (من البيانات الحالية إذا لم ترفع ملفاً):", 100, 3000, 600, step=100)

if "retrained_info" not in st.session_state:
    st.session_state.retrained_info = None

if st.button("Retrain Model"):
    if uploaded_csv is not None:
        sub_df = pd.read_csv(uploaded_csv, header=None)
        X_sub = sub_df.iloc[:, :-1].values.astype(np.float32)
        y_sub = sub_df.iloc[:, -1].values.astype(np.int64)
        source_msg = f"الملف المرفوع ({uploaded_csv.name})"
    else:
        rng = np.random.default_rng(42)
        chosen_idx = rng.choice(len(X), size=min(n_samples, len(X)), replace=False)
        X_sub = X[chosen_idx]
        y_sub = y[chosen_idx]
        source_msg = "البيانات الحالية"

    X_sub_sc = scaler.transform(X_sub)
    unique_classes = np.unique(y_sub)

    if retrain_model in sk_models:
        if retrain_model == "XGBoost" and len(unique_classes) < num_classes:
            st.error("عينة إعادة التدريب لا تحتوي على كل الفئات؛ زد عدد العينات أو ارفع ملفاً يحتوي على فئات متنوعة لـ XGBoost.")
        else:
            sk_models[retrain_model].fit(X_sub_sc, y_sub)
            joblib.dump(sk_models[retrain_model], f"{retrain_model}.joblib")
            st.session_state.retrained_info = {
                "model_name": retrain_model,
                "X_sub": X_sub,
                "y_sub": y_sub,
                "message": (
                    f"تم تحديث {retrain_model} باستخدام {source_msg} على {len(y_sub)} عينة "
                    f"(الفئات الموجودة: {[label_name(c) for c in unique_classes]})."
                ),
            }
    else:
        net = dl_models[retrain_model]
        net.train()
        ds = TensorDataset(
            torch.tensor(X_sub_sc, dtype=torch.float32).unsqueeze(1),
            torch.tensor(y_sub, dtype=torch.long),
        )
        loader = DataLoader(ds, batch_size=128, shuffle=True)
        opt = torch.optim.Adam(net.parameters(), lr=5e-4)
        crit = nn.CrossEntropyLoss()
        for _ in range(3):
            for bx, by in loader:
                bx, by = bx.to(device), by.to(device)
                opt.zero_grad()
                loss = crit(net(bx), by)
                loss.backward()
                opt.step()
        net.eval()
        torch.save(net.state_dict(), f"{retrain_model}.pt")
        st.session_state.retrained_info = {
            "model_name": retrain_model,
            "X_sub": X_sub,
            "y_sub": y_sub,
            "message": (
                f"تم تحديث {retrain_model} باستخدام {source_msg} على {len(y_sub)} عينة "
                f"(الفئات الموجودة: {[label_name(c) for c in unique_classes]})."
            ),
        }

if st.session_state.retrained_info is not None:
    info = st.session_state.retrained_info
    st.success(info["message"])

    X_eval_batch = info["X_sub"]
    y_eval_batch = info["y_sub"]
    active_retrained_model = info["model_name"]

    st.markdown("**استعراض وتوقع أي عينة من الدفعة بعد إعادة التدريب (بدون إعادة تدريب):**")
    batch_idx = st.slider(
        "اختر رقم العينة في الدفعة:",
        0,
        len(X_eval_batch) - 1,
        0,
        key="retrain_batch_idx_slider",
    )
    b_beat = X_eval_batch[batch_idx]
    b_true = int(y_eval_batch[batch_idx])
    b_pred = predict_beat(active_retrained_model, b_beat, scaler, sk_models, dl_models)

    b_plot_col, b_info_col = st.columns([2.2, 1])
    with b_plot_col:
        fig_b, ax_b = plt.subplots(figsize=(7.5, 3.0))
        ax_b.plot(b_beat, linewidth=1.6)
        ax_b.set_title(
            f"Retrained ({active_retrained_model}) | Sample #{batch_idx} | True: {label_name(b_true)} | Pred: {label_name(b_pred)}",
            fontsize=10,
        )
        ax_b.set_xlabel("Sample")
        ax_b.set_ylabel("Amplitude")
        ax_b.grid(True, linestyle="--", alpha=0.35)
        plt.tight_layout()
        st.pyplot(fig_b)
        plt.close(fig_b)

    with b_info_col:
        st.markdown("**الفئة الحقيقية (True Class)**")
        st.info(label_name(b_true))

        st.markdown("**الفئة المتوقعة بعد التحديث (Pred after Retrain)**")
        if b_pred == b_true:
            st.success(label_name(b_pred))
        else:
            st.warning(label_name(b_pred))