#!/usr/bin/env python3
"""数字化转型对企业生产效率影响的面板数据分析脚本.

功能概览:
1. 读取并清洗 `TFP_数字化转型_合并_2011-2024.xlsx`
2. 生成描述性统计、相关性矩阵、平衡面板检查
3. 绘制 TFP / 数字化转型指数趋势图、箱线图、散点图
4. 运行双向固定效应面板回归
5. 运行滞后项稳健性、分维度回归、异质性分析

运行示例:
python3 digital_tfp_panel_analysis.py
python3 digital_tfp_panel_analysis.py --winsorize
python3 digital_tfp_panel_analysis.py --input "/path/to/TFP_数字化转型_合并_2011-2024.xlsx"
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

MISSING_DEPENDENCIES: list[str] = []

try:
    import numpy as np
except ImportError:
    np = None
    MISSING_DEPENDENCIES.append("numpy")

try:
    import pandas as pd
except ImportError:
    pd = None
    MISSING_DEPENDENCIES.append("pandas")

try:
    import seaborn as sns
except ImportError:
    sns = None
    MISSING_DEPENDENCIES.append("seaborn")

try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None
    MISSING_DEPENDENCIES.append("matplotlib")

try:
    from matplotlib import font_manager
except ImportError:
    font_manager = None
try:
    from matplotlib.font_manager import FontProperties
except ImportError:
    FontProperties = None

try:
    import statsmodels.api as sm
except ImportError:
    sm = None
    MISSING_DEPENDENCIES.append("statsmodels")

try:
    from linearmodels.panel import PanelOLS
except ImportError:
    PanelOLS = None
    MISSING_DEPENDENCIES.append("linearmodels")


PANEL_ID = "证券代码"
TIME_COL = "年份"
SHEET_NAME = "合并数据"

DEPENDENT_VARS = {
    "tfp": "TFP全要素生产率",
    "tech_efficiency": "技术效率变化",
    "tech_progress": "技术进步变化",
}

DIGITAL_COL = "数字化转型指数"
DIMENSION_COLS = [
    "战略引领评分",
    "技术驱动评分",
    "组织赋能评分",
    "环境支撑评分",
    "数字化成果评分",
    "数字化应用评分",
]

INPUT_OUTPUT_COLS = [
    "劳动力投入",
    "资本投入",
    "产出变量",
    "实际资本投入",
    "实际产出",
]

OPTIONAL_CATEGORICAL_CONTROLS = ["股权性质编码", "市场类型", "上市状态"]

REQUIRED_COLS = [
    PANEL_ID,
    TIME_COL,
    "劳动力投入",
    "资本投入",
    "产出变量",
    DEPENDENT_VARS["tfp"],
    DEPENDENT_VARS["tech_efficiency"],
    DEPENDENT_VARS["tech_progress"],
    DIGITAL_COL,
    "是否为服务业",
    "是否为制造业",
    "所属省份_TFP",
]

EASTERN_PROVINCES = {
    "北京市",
    "天津市",
    "河北省",
    "上海市",
    "江苏省",
    "浙江省",
    "福建省",
    "山东省",
    "广东省",
    "海南省",
    "辽宁省",
}

DEFAULT_CJK_FONT_PATHS = [
    Path("/System/Library/Fonts/PingFang.ttc"),
    Path("/System/Library/Fonts/Hiragino Sans GB.ttc"),
    Path("/System/Library/Fonts/STHeiti Medium.ttc"),
    Path("/System/Library/Fonts/STHeiti Light.ttc"),
    Path("/Library/Fonts/Arial Unicode.ttf"),
]

DEFAULT_CJK_FONT_NAMES = [
    "PingFang SC",
    "Hiragino Sans GB",
    "STHeiti",
    "Songti SC",
    "Arial Unicode MS",
    "Microsoft YaHei",
    "SimHei",
    "Noto Sans CJK SC",
    "Source Han Sans SC",
    "WenQuanYi Zen Hei",
]

SELECTED_FONT_PATH: Path | None = None
SELECTED_FONT_NAME: str | None = None


def require_dependencies() -> None:
    if not MISSING_DEPENDENCIES:
        return

    deps = ", ".join(sorted(set(MISSING_DEPENDENCIES)))
    raise ModuleNotFoundError(
        "缺少运行依赖: "
        f"{deps}\n"
        "请先安装依赖后再运行，例如：\n"
        "python3 -m pip install -r requirements_panel_analysis.txt"
    )


def parse_args() -> argparse.Namespace:
    default_input = (
        Path(__file__).resolve().parent
        / "数字化转型和企业生产效率"
        / "TFP_数字化转型_合并_2011-2024.xlsx"
    )
    default_output = Path(__file__).resolve().parent / "analysis_outputs"

    parser = argparse.ArgumentParser(
        description="数字化转型对企业生产效率影响的面板数据分析脚本"
    )
    parser.add_argument("--input", type=Path, default=default_input, help="Excel 文件路径")
    parser.add_argument("--sheet", default=SHEET_NAME, help="Sheet 名称")
    parser.add_argument("--output-dir", type=Path, default=default_output, help="结果输出目录")
    parser.add_argument(
        "--font-path",
        type=Path,
        default=None,
        help="可选：手动指定 matplotlib 使用的中文字体文件路径",
    )
    parser.add_argument(
        "--winsorize",
        action="store_true",
        help="对核心连续变量做 1%%-99%% 缩尾处理",
    )
    parser.add_argument(
        "--max-scatter-points",
        type=int,
        default=5000,
        help="散点图最多抽样点数，避免图像过密",
    )
    parser.add_argument(
        "--keep-st",
        action="store_true",
        help="保留 ST/*ST/暂停上市 相关样本；默认剔除",
    )
    parser.add_argument(
        "--keep-extreme-outliers",
        action="store_true",
        help="保留 TFP/技术效率/技术进步的 99.9%% 分位以上极端异常值；默认剔除",
    )
    return parser.parse_args()


def ensure_dirs(output_dir: Path) -> dict[str, Path]:
    dirs = {
        "root": output_dir,
        "data": output_dir / "data",
        "descriptive": output_dir / "descriptive",
        "figures": output_dir / "figures",
        "regressions": output_dir / "regressions",
        "logs": output_dir / "logs",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def configure_chinese_font(font_path: Path | None = None) -> str | None:
    """为 matplotlib/seaborn 自动配置可用中文字体."""
    global SELECTED_FONT_PATH, SELECTED_FONT_NAME

    if plt is None or font_manager is None:
        return None

    selected_font = None
    selected_path = None
    candidate_paths = []

    if font_path is not None:
        candidate_paths.append(font_path)
    candidate_paths.extend(DEFAULT_CJK_FONT_PATHS)

    for candidate_path in candidate_paths:
        if not candidate_path.exists():
            continue
        try:
            font_manager.fontManager.addfont(str(candidate_path))
            selected_font = font_manager.FontProperties(fname=str(candidate_path)).get_name()
            selected_path = candidate_path
            break
        except Exception:
            continue

    if selected_font is None:
        available_font_names = {font.name for font in font_manager.fontManager.ttflist}
        for font_name in DEFAULT_CJK_FONT_NAMES:
            if font_name in available_font_names:
                selected_font = font_name
                break

    if selected_font is not None:
        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["font.sans-serif"] = [selected_font] + [
            font for font in DEFAULT_CJK_FONT_NAMES if font != selected_font
        ]
        plt.rcParams["axes.unicode_minus"] = False
        SELECTED_FONT_NAME = selected_font
        SELECTED_FONT_PATH = selected_path
    else:
        SELECTED_FONT_NAME = None
        SELECTED_FONT_PATH = None

    return selected_font


def apply_font_to_figure(fig) -> None:
    """显式把已选字体应用到当前图像中的文本对象，避免保存时退回默认字体."""
    if FontProperties is None:
        return

    if SELECTED_FONT_PATH is not None:
        font_prop = FontProperties(fname=str(SELECTED_FONT_PATH))
    elif SELECTED_FONT_NAME is not None:
        font_prop = FontProperties(family=SELECTED_FONT_NAME)
    else:
        return

    for text in fig.findobj(match=lambda obj: hasattr(obj, "set_fontproperties")):
        try:
            text.set_fontproperties(font_prop)
        except Exception:
            continue


def normalize_binary(series: pd.Series) -> pd.Series:
    mapped = (
        series.astype(str)
        .str.strip()
        .replace({"是": 1, "否": 0, "True": 1, "False": 0, "1": 1, "0": 0})
    )
    return pd.to_numeric(mapped, errors="coerce")


def validate_columns(df: pd.DataFrame, required: Iterable[str]) -> None:
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise KeyError(f"缺少必要字段: {missing}")


def winsorize_series(series: pd.Series, lower: float = 0.01, upper: float = 0.99) -> pd.Series:
    q_low = series.quantile(lower)
    q_high = series.quantile(upper)
    return series.clip(lower=q_low, upper=q_high)


def safe_log(series: pd.Series) -> pd.Series:
    """仅对正值取自然对数，非正值返回缺失."""
    logged = pd.Series(np.nan, index=series.index, dtype=float)
    positive_mask = series.gt(0)
    logged.loc[positive_mask] = np.log(series.loc[positive_mask])
    return logged


def is_st_series(series: pd.Series) -> pd.Series:
    text = series.fillna("").astype(str).str.upper().str.strip()
    return (
        text.str.contains(r"\*ST", regex=True)
        | text.str.contains(r"(?:^|\\s)ST", regex=True)
        | text.str.contains("暂停上市")
    )


def flag_extreme_outliers(df: pd.DataFrame, metric_cols: list[str], quantile: float = 0.999) -> tuple[pd.Series, dict[str, float], pd.Series]:
    thresholds = {col: float(df[col].quantile(quantile)) for col in metric_cols}

    flag_df = pd.DataFrame(index=df.index)
    for col in metric_cols:
        flag_df[col] = df[col] > thresholds[col]

    reason_series = pd.Series("", index=df.index, dtype=object)
    for col in metric_cols:
        label = f"{col}>P{quantile * 100:.1f}"
        reason_series = np.where(
            flag_df[col],
            np.where(reason_series == "", label, reason_series + "; " + label),
            reason_series,
        )
    reason_series = pd.Series(reason_series, index=df.index, dtype=object)

    return flag_df.any(axis=1), thresholds, reason_series


def load_and_prepare_data(
    input_path: Path,
    sheet_name: str,
    do_winsorize: bool,
    keep_st: bool,
    keep_extreme_outliers: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    df = pd.read_excel(input_path, sheet_name=sheet_name)
    df.columns = [str(col).strip() for col in df.columns]
    validate_columns(df, REQUIRED_COLS)

    df[PANEL_ID] = df[PANEL_ID].astype(str).str.replace(".0", "", regex=False).str.zfill(6)
    df[TIME_COL] = pd.to_numeric(df[TIME_COL], errors="coerce").astype("Int64")

    numeric_cols = set(INPUT_OUTPUT_COLS + list(DEPENDENT_VARS.values()) + [DIGITAL_COL] + DIMENSION_COLS)
    numeric_cols.update(["股权性质编码", "市场类型"])

    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df["is_service"] = normalize_binary(df["是否为服务业"])
    df["is_manufacturing"] = normalize_binary(df["是否为制造业"])
    df["east_region"] = df["所属省份_TFP"].astype(str).str.strip().isin(EASTERN_PROVINCES).astype(int)

    df = df[(df[TIME_COL] >= 2011) & (df[TIME_COL] <= 2024)].copy()
    df = df.sort_values([PANEL_ID, TIME_COL])

    valid_mask = (
        df[DEPENDENT_VARS["tfp"]].gt(0)
        & df["劳动力投入"].ge(0)
        & df["资本投入"].ge(0)
        & df["产出变量"].ge(0)
    )
    df = df.loc[valid_mask].copy()

    if "实际产出" in df.columns:
        df = df.loc[df["实际产出"].fillna(0).ge(0)].copy()
    if "实际资本投入" in df.columns:
        df = df.loc[df["实际资本投入"].fillna(0).ge(0)].copy()

    df["is_st_observation"] = False
    for col in ["证券简称_TFP", "证券简称_EDT", "上市状态"]:
        if col in df.columns:
            df["is_st_observation"] = df["is_st_observation"] | is_st_series(df[col])

    outlier_metrics = [
        DEPENDENT_VARS["tfp"],
        DEPENDENT_VARS["tech_efficiency"],
        DEPENDENT_VARS["tech_progress"],
    ]
    df["is_extreme_outlier"], outlier_thresholds, outlier_reasons = flag_extreme_outliers(
        df,
        outlier_metrics,
        quantile=0.999,
    )
    df["outlier_reason"] = outlier_reasons

    drop_mask = pd.Series(False, index=df.index)
    if not keep_st:
        drop_mask = drop_mask | df["is_st_observation"]
    if not keep_extreme_outliers:
        drop_mask = drop_mask | df["is_extreme_outlier"]

    dropped_df = df.loc[drop_mask].copy()
    df = df.loc[~drop_mask].copy()

    df["ln_labor"] = np.log1p(df["劳动力投入"])
    df["ln_capital"] = np.log1p(df["资本投入"])
    df["ln_output"] = np.log1p(df["产出变量"])
    if "实际资本投入" in df.columns:
        df["ln_real_capital"] = np.log1p(df["实际资本投入"].clip(lower=0))
    if "实际产出" in df.columns:
        df["ln_real_output"] = np.log1p(df["实际产出"].clip(lower=0))

    df["Digital_lag"] = df.groupby(PANEL_ID)[DIGITAL_COL].shift(1)
    df["TFP_lag"] = df.groupby(PANEL_ID)[DEPENDENT_VARS["tfp"]].shift(1)
    df["big_firm"] = (df["ln_capital"] >= df["ln_capital"].median()).astype(int)

    df["ln_tfp"] = safe_log(df[DEPENDENT_VARS["tfp"]])
    df["ln_tech_efficiency"] = safe_log(df[DEPENDENT_VARS["tech_efficiency"]])
    df["ln_tech_progress"] = safe_log(df[DEPENDENT_VARS["tech_progress"]])

    df["tfp_winsor"] = winsorize_series(df[DEPENDENT_VARS["tfp"]])
    df["tech_efficiency_winsor"] = winsorize_series(df[DEPENDENT_VARS["tech_efficiency"]])
    df["tech_progress_winsor"] = winsorize_series(df[DEPENDENT_VARS["tech_progress"]])

    df["ln_tfp_winsor"] = safe_log(df["tfp_winsor"])
    df["ln_tech_efficiency_winsor"] = safe_log(df["tech_efficiency_winsor"])
    df["ln_tech_progress_winsor"] = safe_log(df["tech_progress_winsor"])

    if do_winsorize:
        winsor_cols = [
            DEPENDENT_VARS["tfp"],
            DEPENDENT_VARS["tech_efficiency"],
            DEPENDENT_VARS["tech_progress"],
            DIGITAL_COL,
            "ln_labor",
            "ln_capital",
            "ln_output",
        ]
        for col in DIMENSION_COLS:
            if col in df.columns:
                winsor_cols.append(col)
        for col in winsor_cols:
            if col in df.columns:
                df[col] = winsorize_series(df[col])

    filter_summary = {
        "keep_st": keep_st,
        "keep_extreme_outliers": keep_extreme_outliers,
        "st_removed_rows": int(dropped_df["is_st_observation"].sum()) if not keep_st else 0,
        "extreme_outlier_removed_rows": int(dropped_df["is_extreme_outlier"].sum()) if not keep_extreme_outliers else 0,
        "total_removed_rows": int(len(dropped_df)),
        "outlier_thresholds_p999": outlier_thresholds,
    }

    return df, dropped_df, filter_summary


def save_descriptive_outputs(df: pd.DataFrame, output_dir: Path) -> None:
    summary_cols = [
        DEPENDENT_VARS["tfp"],
        DEPENDENT_VARS["tech_efficiency"],
        DEPENDENT_VARS["tech_progress"],
        "tfp_winsor",
        "tech_efficiency_winsor",
        "tech_progress_winsor",
        "ln_tfp",
        "ln_tfp_winsor",
        DIGITAL_COL,
        "ln_labor",
        "ln_capital",
        "ln_output",
    ]
    summary_cols.extend([col for col in DIMENSION_COLS if col in df.columns])

    desc = df[summary_cols].describe(percentiles=[0.01, 0.05, 0.5, 0.95, 0.99]).T
    desc["missing_rate"] = df[summary_cols].isna().mean()
    desc.to_csv(output_dir / "overall_descriptive_stats.csv", encoding="utf-8-sig")

    corr_cols = [DEPENDENT_VARS["tfp"], DIGITAL_COL, "ln_labor", "ln_capital", "ln_output"]
    corr_cols.extend([col for col in ["ln_tfp", "ln_tfp_winsor", "tfp_winsor"] if col in df.columns])
    corr_cols.extend([col for col in DIMENSION_COLS if col in df.columns])
    corr = df[corr_cols].corr(numeric_only=True)
    corr.to_csv(output_dir / "correlation_matrix.csv", encoding="utf-8-sig")

    yearly = (
        df.groupby(TIME_COL)[[DEPENDENT_VARS["tfp"], DIGITAL_COL, DEPENDENT_VARS["tech_efficiency"], DEPENDENT_VARS["tech_progress"]]]
        .agg(["mean", "median", "std", "count"])
    )
    yearly.to_csv(output_dir / "yearly_summary.csv", encoding="utf-8-sig")

    group_summary = (
        df.groupby("is_manufacturing")[[DEPENDENT_VARS["tfp"], DIGITAL_COL, "ln_labor", "ln_capital"]]
        .agg(["mean", "median", "std", "count"])
    )
    group_summary.to_csv(output_dir / "manufacturing_vs_nonmanufacturing_summary.csv", encoding="utf-8-sig")

    province_mean = (
        df.groupby("所属省份_TFP")[[DEPENDENT_VARS["tfp"], DIGITAL_COL]]
        .mean()
        .sort_values(by=DEPENDENT_VARS["tfp"], ascending=False)
    )
    province_mean.to_csv(output_dir / "province_mean_comparison.csv", encoding="utf-8-sig")

    industry_mean = (
        df.groupby("行业名称")[[DEPENDENT_VARS["tfp"], DIGITAL_COL]]
        .mean()
        .sort_values(by=DEPENDENT_VARS["tfp"], ascending=False)
    )
    industry_mean.to_csv(output_dir / "industry_mean_comparison.csv", encoding="utf-8-sig")

    firm_obs = df.groupby(PANEL_ID)[TIME_COL].nunique().rename("observed_years")
    balance_stats = firm_obs.describe().to_frame(name="observed_years")
    balance_stats.to_csv(output_dir / "panel_balance_stats.csv", encoding="utf-8-sig")
    firm_obs.to_csv(output_dir / "panel_balance_by_firm.csv", encoding="utf-8-sig")

    outlier_report = pd.DataFrame(
        [
            {
                "variable": DEPENDENT_VARS["tfp"],
                "mean_raw": df[DEPENDENT_VARS["tfp"]].mean(),
                "median_raw": df[DEPENDENT_VARS["tfp"]].median(),
                "p99_raw": df[DEPENDENT_VARS["tfp"]].quantile(0.99),
                "max_raw": df[DEPENDENT_VARS["tfp"]].max(),
                "mean_winsor": df["tfp_winsor"].mean(),
                "median_winsor": df["tfp_winsor"].median(),
                "p99_winsor": df["tfp_winsor"].quantile(0.99),
                "max_winsor": df["tfp_winsor"].max(),
            },
            {
                "variable": DEPENDENT_VARS["tech_efficiency"],
                "mean_raw": df[DEPENDENT_VARS["tech_efficiency"]].mean(),
                "median_raw": df[DEPENDENT_VARS["tech_efficiency"]].median(),
                "p99_raw": df[DEPENDENT_VARS["tech_efficiency"]].quantile(0.99),
                "max_raw": df[DEPENDENT_VARS["tech_efficiency"]].max(),
                "mean_winsor": df["tech_efficiency_winsor"].mean(),
                "median_winsor": df["tech_efficiency_winsor"].median(),
                "p99_winsor": df["tech_efficiency_winsor"].quantile(0.99),
                "max_winsor": df["tech_efficiency_winsor"].max(),
            },
            {
                "variable": DEPENDENT_VARS["tech_progress"],
                "mean_raw": df[DEPENDENT_VARS["tech_progress"]].mean(),
                "median_raw": df[DEPENDENT_VARS["tech_progress"]].median(),
                "p99_raw": df[DEPENDENT_VARS["tech_progress"]].quantile(0.99),
                "max_raw": df[DEPENDENT_VARS["tech_progress"]].max(),
                "mean_winsor": df["tech_progress_winsor"].mean(),
                "median_winsor": df["tech_progress_winsor"].median(),
                "p99_winsor": df["tech_progress_winsor"].quantile(0.99),
                "max_winsor": df["tech_progress_winsor"].max(),
            },
        ]
    )
    outlier_report.to_csv(output_dir / "outlier_diagnostic.csv", index=False, encoding="utf-8-sig")


def plot_outputs(df: pd.DataFrame, output_dir: Path, max_scatter_points: int) -> None:
    sns.set_theme(style="whitegrid", context="talk")

    yearly = (
        df.groupby(TIME_COL)[[DEPENDENT_VARS["tfp"], DIGITAL_COL]]
        .mean()
        .reset_index()
    )
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    sns.lineplot(data=yearly, x=TIME_COL, y=DEPENDENT_VARS["tfp"], marker="o", ax=axes[0], color="#1f77b4")
    axes[0].set_title("TFP 年度均值趋势")
    axes[0].set_xlabel("年份")
    axes[0].set_ylabel("TFP全要素生产率")

    sns.lineplot(data=yearly, x=TIME_COL, y=DIGITAL_COL, marker="o", ax=axes[1], color="#d62728")
    axes[1].set_title("数字化转型指数年度均值趋势")
    axes[1].set_xlabel("年份")
    axes[1].set_ylabel("数字化转型指数")
    apply_font_to_figure(fig)
    fig.tight_layout()
    fig.savefig(output_dir / "yearly_trends.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    grouped = (
        df.assign(
            行业类型=np.where(df["is_manufacturing"].eq(1), "制造业", np.where(df["is_service"].eq(1), "服务业", "其他"))
        )
        .groupby([TIME_COL, "行业类型"])[[DEPENDENT_VARS["tfp"], DIGITAL_COL]]
        .mean()
        .reset_index()
    )
    fig, axes = plt.subplots(1, 2, figsize=(18, 6))
    sns.lineplot(data=grouped, x=TIME_COL, y=DEPENDENT_VARS["tfp"], hue="行业类型", marker="o", ax=axes[0])
    axes[0].set_title("分行业类型 TFP 趋势")
    axes[0].set_xlabel("年份")
    axes[0].set_ylabel("TFP全要素生产率")

    sns.lineplot(data=grouped, x=TIME_COL, y=DIGITAL_COL, hue="行业类型", marker="o", ax=axes[1])
    axes[1].set_title("分行业类型数字化转型趋势")
    axes[1].set_xlabel("年份")
    axes[1].set_ylabel("数字化转型指数")
    apply_font_to_figure(fig)
    fig.tight_layout()
    fig.savefig(output_dir / "yearly_trends_by_group.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    box_df = df.assign(
        行业类型=np.where(df["is_manufacturing"].eq(1), "制造业", np.where(df["is_service"].eq(1), "服务业", "其他"))
    )
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    sns.boxplot(data=box_df, x="行业类型", y=DEPENDENT_VARS["tfp"], ax=axes[0], palette="Set2")
    axes[0].set_title("不同企业类型 TFP 分布")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("TFP全要素生产率")

    sns.boxplot(data=box_df, x="行业类型", y=DIGITAL_COL, ax=axes[1], palette="Set3")
    axes[1].set_title("不同企业类型数字化指数分布")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("数字化转型指数")
    apply_font_to_figure(fig)
    fig.tight_layout()
    fig.savefig(output_dir / "boxplots_by_group.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    scatter_df = df[[DIGITAL_COL, DEPENDENT_VARS["tfp"]]].dropna().copy()
    if len(scatter_df) > max_scatter_points:
        scatter_df = scatter_df.sample(max_scatter_points, random_state=42)

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.regplot(
        data=scatter_df,
        x=DIGITAL_COL,
        y=DEPENDENT_VARS["tfp"],
        lowess=True,
        scatter_kws={"alpha": 0.25, "s": 30, "color": "#1f77b4"},
        line_kws={"color": "#d62728", "lw": 2},
        ax=ax,
    )
    ax.set_title("数字化转型指数与 TFP 的双变量关系")
    apply_font_to_figure(fig)
    fig.tight_layout()
    fig.savefig(output_dir / "digital_vs_tfp_scatter_lowess.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    top_provinces = (
        df.groupby("所属省份_TFP")[DEPENDENT_VARS["tfp"]]
        .mean()
        .sort_values(ascending=False)
        .head(20)
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(12, 8))
    sns.barplot(data=top_provinces, x=DEPENDENT_VARS["tfp"], y="所属省份_TFP", ax=ax, palette="Blues_r")
    ax.set_title("各省份平均 TFP 对比（前20）")
    ax.set_xlabel("平均 TFP")
    ax.set_ylabel("省份")
    apply_font_to_figure(fig)
    fig.tight_layout()
    fig.savefig(output_dir / "province_tfp_comparison_top20.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def build_regression_sample(
    df: pd.DataFrame,
    dependent: str,
    core_vars: list[str],
    extra_numeric_controls: list[str] | None = None,
) -> pd.DataFrame:
    controls = ["ln_labor", "ln_capital"]
    if extra_numeric_controls:
        controls.extend(extra_numeric_controls)

    use_cols = [PANEL_ID, TIME_COL, dependent] + core_vars + controls
    use_cols.extend([col for col in OPTIONAL_CATEGORICAL_CONTROLS if col in df.columns])
    use_cols = [col for col in dict.fromkeys(use_cols) if col in df.columns]

    reg_df = df[use_cols].copy()
    categorical_controls = [col for col in OPTIONAL_CATEGORICAL_CONTROLS if col in reg_df.columns]
    reg_df = pd.get_dummies(reg_df, columns=categorical_controls, drop_first=True, dtype=float)
    reg_df = reg_df.dropna()
    reg_df = reg_df.set_index([PANEL_ID, TIME_COL]).sort_index()

    for col in reg_df.columns:
        reg_df[col] = pd.to_numeric(reg_df[col], errors="coerce")
    reg_df = reg_df.dropna()
    return reg_df


def fit_fe_model(
    df: pd.DataFrame,
    dependent: str,
    core_vars: list[str],
    model_name: str,
    output_dir: Path,
    extra_numeric_controls: list[str] | None = None,
    cluster_time: bool = False,
) -> dict[str, object]:
    reg_df = build_regression_sample(df, dependent, core_vars, extra_numeric_controls=extra_numeric_controls)
    y = reg_df[dependent]
    X = reg_df.drop(columns=[dependent])
    X = sm.add_constant(X, has_constant="add")

    model = PanelOLS(
        dependent=y,
        exog=X,
        entity_effects=True,
        time_effects=True,
        drop_absorbed=True,
        check_rank=False,
    )
    result = model.fit(cov_type="clustered", cluster_entity=True, cluster_time=cluster_time)

    params = pd.DataFrame(
        {
            "coef": result.params,
            "std_err": result.std_errors,
            "t_stat": result.tstats,
            "p_value": result.pvalues,
        }
    )
    params["ci_low"] = result.conf_int().iloc[:, 0]
    params["ci_high"] = result.conf_int().iloc[:, 1]

    params.to_csv(output_dir / f"{model_name}_coefficients.csv", encoding="utf-8-sig")
    with open(output_dir / f"{model_name}_summary.txt", "w", encoding="utf-8") as fp:
        fp.write(result.summary.as_text())

    model_info = {
        "model_name": model_name,
        "dependent": dependent,
        "core_vars": ",".join(core_vars),
        "nobs": int(result.nobs),
        "rsquared_within": getattr(result, "rsquared_within", np.nan),
        "rsquared_overall": getattr(result, "rsquared_overall", np.nan),
        "f_statistic": getattr(getattr(result, "f_statistic", None), "stat", np.nan),
        "f_pvalue": getattr(getattr(result, "f_statistic", None), "pval", np.nan),
        "f_statistic_robust": getattr(getattr(result, "f_statistic_robust", None), "stat", np.nan),
        "f_pvalue_robust": getattr(getattr(result, "f_statistic_robust", None), "pval", np.nan),
        "cluster_time": cluster_time,
    }

    for idx, var_name in enumerate(core_vars, start=1):
        if var_name in params.index:
            model_info[f"core_var_{idx}"] = var_name
            model_info[f"core_var_{idx}_coef"] = params.loc[var_name, "coef"]
            model_info[f"core_var_{idx}_p_value"] = params.loc[var_name, "p_value"]
            model_info[f"core_var_{idx}_ci_low"] = params.loc[var_name, "ci_low"]
            model_info[f"core_var_{idx}_ci_high"] = params.loc[var_name, "ci_high"]

    return model_info


def run_regressions(df: pd.DataFrame, output_dir: Path) -> None:
    model_rows: list[dict[str, object]] = []

    model_rows.append(
        fit_fe_model(
            df=df,
            dependent=DEPENDENT_VARS["tfp"],
            core_vars=[DIGITAL_COL],
            model_name="baseline_tfp_fe",
            output_dir=output_dir,
        )
    )

    model_rows.append(
        fit_fe_model(
            df=df,
            dependent="ln_tfp",
            core_vars=[DIGITAL_COL],
            model_name="baseline_ln_tfp_fe",
            output_dir=output_dir,
        )
    )

    model_rows.append(
        fit_fe_model(
            df=df,
            dependent=DEPENDENT_VARS["tfp"],
            core_vars=["Digital_lag"],
            model_name="lagged_digital_tfp_fe",
            output_dir=output_dir,
        )
    )

    model_rows.append(
        fit_fe_model(
            df=df,
            dependent="ln_tfp",
            core_vars=["Digital_lag"],
            model_name="lagged_digital_ln_tfp_fe",
            output_dir=output_dir,
        )
    )

    model_rows.append(
        fit_fe_model(
            df=df,
            dependent="tfp_winsor",
            core_vars=[DIGITAL_COL],
            model_name="baseline_tfp_winsor_fe",
            output_dir=output_dir,
        )
    )

    model_rows.append(
        fit_fe_model(
            df=df,
            dependent="ln_tfp_winsor",
            core_vars=[DIGITAL_COL],
            model_name="baseline_ln_tfp_winsor_fe",
            output_dir=output_dir,
        )
    )

    model_rows.append(
        fit_fe_model(
            df=df,
            dependent="ln_tfp_winsor",
            core_vars=[DIGITAL_COL],
            model_name="baseline_ln_tfp_winsor_twowaycluster_fe",
            output_dir=output_dir,
            cluster_time=True,
        )
    )

    model_rows.append(
        fit_fe_model(
            df=df,
            dependent="tfp_winsor",
            core_vars=["Digital_lag"],
            model_name="lagged_digital_tfp_winsor_fe",
            output_dir=output_dir,
        )
    )

    model_rows.append(
        fit_fe_model(
            df=df,
            dependent="ln_tfp_winsor",
            core_vars=["Digital_lag"],
            model_name="lagged_digital_ln_tfp_winsor_fe",
            output_dir=output_dir,
        )
    )

    model_rows.append(
        fit_fe_model(
            df=df,
            dependent=DEPENDENT_VARS["tech_efficiency"],
            core_vars=[DIGITAL_COL],
            model_name="tech_efficiency_fe",
            output_dir=output_dir,
        )
    )

    model_rows.append(
        fit_fe_model(
            df=df,
            dependent="tech_efficiency_winsor",
            core_vars=[DIGITAL_COL],
            model_name="tech_efficiency_winsor_fe",
            output_dir=output_dir,
        )
    )

    model_rows.append(
        fit_fe_model(
            df=df,
            dependent=DEPENDENT_VARS["tech_progress"],
            core_vars=[DIGITAL_COL],
            model_name="tech_progress_fe",
            output_dir=output_dir,
        )
    )

    model_rows.append(
        fit_fe_model(
            df=df,
            dependent="tech_progress_winsor",
            core_vars=[DIGITAL_COL],
            model_name="tech_progress_winsor_fe",
            output_dir=output_dir,
        )
    )

    for dimension_col in DIMENSION_COLS:
        if dimension_col not in df.columns:
            continue
        model_rows.append(
            fit_fe_model(
                df=df,
                dependent=DEPENDENT_VARS["tfp"],
                core_vars=[dimension_col],
                model_name=f"dimension_{dimension_col}_fe",
                output_dir=output_dir,
            )
        )

    interaction_df = df.copy()
    interaction_df["digital_x_manufacturing"] = interaction_df[DIGITAL_COL] * interaction_df["is_manufacturing"]
    interaction_df["digital_x_east"] = interaction_df[DIGITAL_COL] * interaction_df["east_region"]
    interaction_df["digital_x_bigfirm"] = interaction_df[DIGITAL_COL] * interaction_df["big_firm"]

    model_rows.append(
        fit_fe_model(
            df=interaction_df,
            dependent=DEPENDENT_VARS["tfp"],
            core_vars=[DIGITAL_COL, "digital_x_manufacturing"],
            model_name="heterogeneity_manufacturing_interaction_fe",
            output_dir=output_dir,
        )
    )

    model_rows.append(
        fit_fe_model(
            df=interaction_df,
            dependent=DEPENDENT_VARS["tfp"],
            core_vars=[DIGITAL_COL, "digital_x_east"],
            model_name="heterogeneity_east_interaction_fe",
            output_dir=output_dir,
        )
    )

    model_rows.append(
        fit_fe_model(
            df=interaction_df,
            dependent=DEPENDENT_VARS["tfp"],
            core_vars=[DIGITAL_COL, "digital_x_bigfirm"],
            model_name="heterogeneity_bigfirm_interaction_fe",
            output_dir=output_dir,
        )
    )

    subgroup_specs = [
        ("manufacturing", df["is_manufacturing"].eq(1)),
        ("service", df["is_service"].eq(1)),
        ("eastern_region", df["east_region"].eq(1)),
        ("central_west_region", df["east_region"].eq(0)),
    ]

    for label, mask in subgroup_specs:
        subgroup_df = df.loc[mask].copy()
        if subgroup_df.empty:
            continue
        model_rows.append(
            fit_fe_model(
                df=subgroup_df,
                dependent=DEPENDENT_VARS["tfp"],
                core_vars=[DIGITAL_COL],
                model_name=f"subgroup_{label}_tfp_fe",
                output_dir=output_dir,
            )
        )

    summary_df = pd.DataFrame(model_rows)
    summary_df.to_csv(output_dir / "model_overview.csv", index=False, encoding="utf-8-sig")


def save_metadata(
    df: pd.DataFrame,
    input_path: Path,
    output_dir: Path,
    winsorize: bool,
    selected_font: str | None,
    filter_summary: dict[str, object],
) -> None:
    metadata = {
        "input_file": str(input_path),
        "rows_after_cleaning": int(len(df)),
        "firms": int(df[PANEL_ID].nunique()),
        "years": sorted(df[TIME_COL].dropna().unique().tolist()),
        "year_min": int(df[TIME_COL].min()),
        "year_max": int(df[TIME_COL].max()),
        "winsorize": winsorize,
        "selected_font": selected_font,
        "selected_font_path": str(SELECTED_FONT_PATH) if SELECTED_FONT_PATH else None,
        "filter_summary": filter_summary,
        "columns": df.columns.tolist(),
    }
    with open(output_dir / "run_metadata.json", "w", encoding="utf-8") as fp:
        json.dump(metadata, fp, ensure_ascii=False, indent=2)


def main() -> None:
    args = parse_args()
    require_dependencies()
    dirs = ensure_dirs(args.output_dir)
    selected_font = configure_chinese_font(args.font_path)

    df, dropped_df, filter_summary = load_and_prepare_data(
        args.input,
        args.sheet,
        args.winsorize,
        keep_st=args.keep_st,
        keep_extreme_outliers=args.keep_extreme_outliers,
    )
    df.to_csv(dirs["data"] / "cleaned_panel_data.csv", index=False, encoding="utf-8-sig")
    dropped_df.to_csv(dirs["data"] / "dropped_st_and_outliers.csv", index=False, encoding="utf-8-sig")

    save_descriptive_outputs(df, dirs["descriptive"])
    plot_outputs(df, dirs["figures"], args.max_scatter_points)
    run_regressions(df, dirs["regressions"])
    save_metadata(df, args.input, dirs["logs"], args.winsorize, selected_font, filter_summary)

    print("分析完成。结果输出目录：", dirs["root"])
    print("样本筛选摘要：", json.dumps(filter_summary, ensure_ascii=False))
    if selected_font:
        print("已启用中文字体：", selected_font)
    else:
        print("未检测到可用中文字体，图中中文可能显示异常。")


if __name__ == "__main__":
    main()
