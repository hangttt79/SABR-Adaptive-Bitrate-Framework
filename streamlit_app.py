import os
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import config

ROOT_DIR = Path(__file__).resolve().parent
VIDEO_LEN = 48
BITS_IN_BYTE = 8.0
MILLISEC_IN_SEC = 1000.0
M_IN_B = 1000000.0

KNOWN_SCHEMES = [
    "sim_ppo_sb",
    "sim_rl",
    "sim_cmc",
    "sim_bb",
    "sim_bola",
    "sim_quetra",
    "sim_rmpc",
    "sim_bs",
    "sim_mfd",
]

SCHEME_LABELS = {
    "sim_ppo_sb": "SABR (PPO)",
    "sim_rl": "Pensieve (RL)",
    "sim_cmc": "Comyco",
    "sim_bb": "Buffer-Based (BB)",
    "sim_bola": "BOLA",
    "sim_quetra": "QUETRA",
    "sim_rmpc": "RobustMPC",
    "sim_bs": "Beam Search (Oracle)",
    "sim_mfd": "MPC-FD (Oracle)",
}


st.set_page_config(
    page_title="SABR — Adaptive Bitrate Demo",
    page_icon="📺",
    layout="wide",
)


def list_trace_dirs(base_trace_dir: Path) -> list[str]:
    """Return available trace directories under ABRBench/trace."""
    if not base_trace_dir.exists():
        return []
    dirs = []
    for path in sorted(base_trace_dir.rglob("*")):
        if path.is_dir():
            has_files = any(p.is_file() for p in path.iterdir())
            if has_files:
                dirs.append(path.relative_to(ROOT_DIR).as_posix())
    return dirs


def list_model_dirs(base_model_dir: Path) -> list[str]:
    """Return saved model directories containing abr_model.zip."""
    if not base_model_dir.exists():
        return []
    dirs = []
    for path in sorted(base_model_dir.rglob("abr_model.zip")):
        dirs.append(path.parent.relative_to(ROOT_DIR).as_posix())
    return dirs


def list_result_dirs(base_results_dir: Path) -> list[str]:
    """Return subdirectories under test_results containing log_sim_* files."""
    if not base_results_dir.exists():
        return []
    dirs = []
    for path in sorted(base_results_dir.iterdir()):
        if path.is_dir() and any(
            p.is_file() and p.name.startswith("log_sim_") for p in path.iterdir()
        ):
            dirs.append(path.relative_to(ROOT_DIR).as_posix())
    return dirs


def detect_scheme(filename: str) -> str | None:
    """Extract scheme identifier from a log_sim_* filename."""
    for scheme in KNOWN_SCHEMES:
        prefix = f"log_{scheme}_"
        if filename.startswith(prefix):
            return scheme
    if filename.startswith("log_sim_"):
        parts = filename.split("_")
        if len(parts) >= 3:
            return f"{parts[1]}_{parts[2]}"
    return None


@st.cache_data(show_spinner=False)
def load_qoe_results(results_dir_str: str) -> tuple[pd.DataFrame, dict[str, list[float]]]:
    """Parse log_sim_* files and compute per-trace QoE, bitrate, and rebuffer metrics."""
    results_dir = ROOT_DIR / results_dir_str
    if not results_dir.exists():
        return pd.DataFrame(), {}

    records = []
    rewards_by_scheme: dict[str, list[float]] = {}

    for log_path in sorted(results_dir.iterdir()):
        if not log_path.is_file() or not log_path.name.startswith("log_sim_"):
            continue
        scheme = detect_scheme(log_path.name)
        if not scheme or scheme == "sim_dp":
            continue

        trace_name = log_path.name[len(f"log_{scheme}_") :]
        bit_rates = []
        rebufs = []
        rewards = []

        with log_path.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                parts = line.split()
                if len(parts) <= 1:
                    break
                try:
                    bit_rates.append(float(parts[1]))
                    rebufs.append(float(parts[3]))
                    rewards.append(float(parts[-1]))
                except (ValueError, IndexError):
                    continue

        if len(rewards) < 2:
            continue

        end_idx = min(len(rewards), VIDEO_LEN)
        total_qoe = float(np.sum(rewards[1:end_idx]))
        mean_bitrate_mbps = float(np.mean(bit_rates[1:end_idx])) / 1000.0
        total_rebuf = float(np.sum(rebufs[1:end_idx]))

        rewards_by_scheme.setdefault(scheme, []).append(total_qoe)
        records.append(
            {
                "scheme": scheme,
                "label": SCHEME_LABELS.get(scheme, scheme),
                "trace": trace_name,
                "qoe": total_qoe,
                "bitrate_mbps": mean_bitrate_mbps,
                "rebuf_s": total_rebuf,
                "chunks": end_idx,
            }
        )

    return pd.DataFrame(records), rewards_by_scheme


def run_script(cmd: list[str]) -> tuple[int, str]:
    """Run a Python script in the project root and capture combined output."""
    completed = subprocess.run(
        cmd,
        cwd=str(ROOT_DIR),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    output = (completed.stdout or "") + ("\n" + completed.stderr if completed.stderr else "")
    return completed.returncode, output.strip()


# ---------- Sidebar: Project Configuration ----------
with st.sidebar:
    st.header("⚙️ Cấu hình hiện tại")
    st.write(f"**Dataset:** `{config._DATASET}`")
    st.write(f"**Bitrates (Kbps):** `{config.VIDEO_BIT_RATE}`")
    st.write(f"**Rebuf Penalty:** `{config.REBUF_PENALTY}`")
    st.write(f"**Log Dir:** `{config.LOG_FILE_DIR}`")

    st.divider()
    st.subheader("🔗 TensorBoard")
    st.code(
        "tensorboard --logdir=./model_data/sabr/tensorboard --port=6006",
        language="powershell",
    )
    st.caption("Mở http://localhost:6006 trên Chrome sau khi chạy lệnh trên.")


# ---------- Main Header ----------
st.title("📺 SABR — Adaptive Bitrate Framework")
st.caption(
    "Giao diện demo & trình bày kết quả nghiên cứu (Behavior Cloning Pretraining + PPO Fine-Tuning)"
)

tab_eval, tab_results, tab_train = st.tabs(
    ["🚀 Chạy Đánh Giá (Demo)", "📊 Kết Quả & Biểu Đồ QoE", "🧠 Huấn Luyện & Logs"]
)

# ---------- Tab 1: Run Evaluation ----------
with tab_eval:
    st.subheader("Đánh giá mô hình SABR đã huấn luyện")

    model_dirs = list_model_dirs(ROOT_DIR / "model_data")
    trace_dirs = list_trace_dirs(ROOT_DIR / "ABRBench" / "trace")

    col1, col2 = st.columns(2)
    with col1:
        selected_model = st.selectbox(
            "Chọn mô hình đã lưu",
            options=model_dirs if model_dirs else ["(Không tìm thấy model trong model_data/)"],
        )
    with col2:
        default_trace = (
            config.TEST_TRACES[0]
            if isinstance(config.TEST_TRACES, list) and config.TEST_TRACES
            else str(config.TEST_TRACES)
        )
        trace_options = ["default (theo config.py)"] + trace_dirs
        selected_trace = st.selectbox("Chọn tập trace kiểm thử", options=trace_options)

    log_dir_input = st.text_input("Thư mục lưu log kết quả", value=config.LOG_FILE_DIR)

    if st.button("▶ Chạy đánh giá SABR (test_ppo_sb.py)", type="primary", disabled=not model_dirs):
        is_default_trace = selected_trace.startswith("default")
        is_default_log = log_dir_input.strip() == config.LOG_FILE_DIR
        if is_default_trace and is_default_log:
            cmd = [sys.executable, "test_ppo_sb.py", f"./{selected_model}"]
        else:
            trace_arg = "default" if is_default_trace else f"./{selected_trace}/"
            log_arg = "default" if is_default_log else log_dir_input.strip()
            cmd = [sys.executable, "test_ppo_sb.py", f"./{selected_model}", trace_arg, log_arg]
        with st.spinner("Đang chạy mô phỏng đánh giá SABR..."):
            rc, out = run_script(cmd)
        st.cache_data.clear()
        if rc == 0:
            st.success("Đánh giá hoàn tất! Chuyển sang tab 'Kết Quả & Biểu Đồ QoE' để xem biểu đồ.")
        else:
            st.error(f"Script kết thúc với mã lỗi {rc}.")
        with st.expander("Xem log chạy chi tiết", expanded=True):
            st.code(out or "(Không có output)")

    st.divider()
    st.subheader("Chạy nhanh Baseline dựa trên luật (Rule-based)")
    if config._DATASET in ("ABRBench-3G", "ABRBench-4G+"):
        st.info(
            f"Lưu ý: Dataset hiện tại là `{config._DATASET}` (bộ gộp). "
            "Các baseline rule-based yêu cầu chọn một tập trace đơn lẻ trong `config.py` "
            "(ví dụ `FCC-18`, `Norway3G`, `Lumos5G`...)."
        )

    bcol1, bcol2, bcol3, bcol4 = st.columns(4)
    baseline_scripts = [
        (bcol1, "BOLA", "bola.py"),
        (bcol2, "Buffer-Based (BB)", "bb.py"),
        (bcol3, "QUETRA", "quetra.py"),
        (bcol4, "RobustMPC", "run_rmpc_c_version.py"),
    ]
    for col, label, script_name in baseline_scripts:
        with col:
            if st.button(f"▶ {label}", use_container_width=True):
                with st.spinner(f"Đang chạy {script_name}..."):
                    rc, out = run_script([sys.executable, script_name])
                st.cache_data.clear()
                if rc == 0:
                    st.success(f"{label} hoàn tất!")
                else:
                    st.error(f"{label} lỗi (code {rc})")
                if out:
                    st.code(out)


# ---------- Tab 2: Results & Plots ----------
with tab_results:
    st.subheader("Tổng hợp kết quả QoE")

    result_dirs = list_result_dirs(ROOT_DIR / "test_results")
    if not result_dirs:
        st.warning("Chưa tìm thấy file `log_sim_*` nào trong `test_results/`. Hãy chạy đánh giá ở tab đầu tiên.")
    else:
        chosen_dir = st.selectbox("Chọn thư mục kết quả", options=result_dirs)
        df, rewards_by_scheme = load_qoe_results(chosen_dir)

        if df.empty:
            st.warning(f"Không đọc được dữ liệu QoE hợp lệ trong `{chosen_dir}`.")
        else:
            summary = (
                df.groupby(["scheme", "label"], as_index=False)
                .agg(
                    traces=("qoe", "count"),
                    mean_qoe=("qoe", "mean"),
                    median_qoe=("qoe", "median"),
                    std_qoe=("qoe", "std"),
                    mean_bitrate_mbps=("bitrate_mbps", "mean"),
                    mean_rebuf_s=("rebuf_s", "mean"),
                )
                .sort_values("mean_qoe", ascending=False)
            )

            # Top KPI cards
            kpi_cols = st.columns(min(len(summary), 4))
            for idx, (_, row) in enumerate(summary.head(4).iterrows()):
                with kpi_cols[idx]:
                    st.metric(
                        label=row["label"],
                        value=f"{row['mean_qoe']:.2f} QoE",
                        delta=f"{row['mean_bitrate_mbps']:.2f} Mbps | {int(row['traces'])} traces",
                    )

            st.markdown("#### Bảng so sánh chi tiết")
            display_df = summary.rename(
                columns={
                    "label": "Thuật toán",
                    "scheme": "Mã log",
                    "traces": "Số trace",
                    "mean_qoe": "QoE trung bình",
                    "median_qoe": "QoE trung vị",
                    "std_qoe": "Độ lệch chuẩn",
                    "mean_bitrate_mbps": "Bitrate TB (Mbps)",
                    "mean_rebuf_s": "Rebuffer TB (s)",
                }
            )
            st.dataframe(
                display_df.style.format(
                    {
                        "QoE trung bình": "{:.2f}",
                        "QoE trung vị": "{:.2f}",
                        "Độ lệch chuẩn": "{:.2f}",
                        "Bitrate TB (Mbps)": "{:.2f}",
                        "Rebuffer TB (s)": "{:.2f}",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )

            # Charts
            chart_col1, chart_col2 = st.columns(2)

            with chart_col1:
                st.markdown("#### So sánh QoE trung bình")
                fig_bar, ax_bar = plt.subplots(figsize=(6, 4))
                bars = ax_bar.barh(summary["label"], summary["mean_qoe"], color="#2E7D32")
                ax_bar.invert_yaxis()
                ax_bar.set_xlabel("Mean QoE")
                ax_bar.grid(axis="x", linestyle="--", alpha=0.4)
                for bar in bars:
                    w = bar.get_width()
                    ax_bar.text(w, bar.get_y() + bar.get_height() / 2, f" {w:.1f}", va="center")
                st.pyplot(fig_bar)
                plt.close(fig_bar)

            with chart_col2:
                st.markdown("#### Phân phối tích lũy QoE (CDF)")
                fig_cdf, ax_cdf = plt.subplots(figsize=(6, 4))
                for _, row in summary.iterrows():
                    vals = np.sort(rewards_by_scheme[row["scheme"]])
                    cdf = np.arange(1, len(vals) + 1) / len(vals)
                    ax_cdf.plot(vals, cdf, label=f"{row['label']} ({row['mean_qoe']:.1f})", linewidth=2)
                ax_cdf.set_xlabel("Total QoE per Trace")
                ax_cdf.set_ylabel("CDF")
                ax_cdf.grid(True, linestyle="--", alpha=0.4)
                ax_cdf.legend(fontsize=8)
                st.pyplot(fig_cdf)
                plt.close(fig_cdf)


# ---------- Tab 3: Training & Logs ----------
with tab_train:
    st.subheader("Lịch sử huấn luyện & TensorBoard")

    results_txt = ROOT_DIR / "Results_SABR.txt"
    if results_txt.exists():
        st.markdown("#### Tóm tắt từ `Results_SABR.txt`")
        st.code(results_txt.read_text(encoding="utf-8", errors="ignore"))

    tb_root = ROOT_DIR / "model_data" / "sabr" / "tensorboard"
    if tb_root.exists():
        runs = sorted([p.relative_to(ROOT_DIR).as_posix() for p in tb_root.rglob("events.out.tfevents.*")])
        st.markdown(f"#### TensorBoard Event Logs ({len(runs)} runs)")
        if runs:
            st.write(runs)
        st.info("Mở http://localhost:6006 trên Chrome nếu bạn đã chạy TensorBoard trong Terminal.")

    st.markdown("#### Lệnh huấn luyện từ Terminal VS Code")
    st.code(
        "# Huấn luyện SABR (BC + PPO)\n"
        "python train_sabr.py\n\n"
        "# Huấn luyện baselines học máy\n"
        "python train_comyco.py\n"
        "python train_pensieve.py",
        language="powershell",
    )
