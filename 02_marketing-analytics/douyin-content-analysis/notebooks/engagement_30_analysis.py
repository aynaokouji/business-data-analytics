#!/usr/bin/env python3
"""Compute the balanced 30-video Bilibili 3C engagement analysis.

Inputs:
- data/douyin_videos_template.csv (2026-12-12 unified snapshot)
- drafts/hook-coding-30.csv (machine-transcript hook/CTA/cost coding)

Outputs:
- drafts/engagement-30-metrics.json (every number cited in the report)
- outputs/engagement-30.png

Run with the churn venv, which already has pandas/numpy/scipy/matplotlib:
    ~/workspace/.venvs/churn/bin/python notebooks/engagement_30_analysis.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

PROJECT = Path(__file__).resolve().parents[1]
DATA_CSV = PROJECT / "data" / "douyin_videos_template.csv"
CODING_CSV = PROJECT / "drafts" / "hook-coding-30.csv"
METRICS_JSON = PROJECT / "drafts" / "engagement-30-metrics.json"
CHART_PNG = PROJECT / "outputs" / "engagement-30.png"

COMPONENTS = ["点赞", "投币", "收藏", "评论", "分享"]
RATE_COLUMNS = [f"{name}率" for name in COMPONENTS]


def clean(value):
    """Convert numpy/pandas scalars and NaN to JSON-safe values."""
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        value = float(value)
        return None if np.isnan(value) else value
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def summary(series: pd.Series) -> dict:
    series = series.dropna()
    return {
        "n": int(len(series)),
        "mean": float(series.mean()) if len(series) else None,
        "median": float(series.median()) if len(series) else None,
        "min": float(series.min()) if len(series) else None,
        "max": float(series.max()) if len(series) else None,
        "sd": float(series.std(ddof=1)) if len(series) > 1 else None,
    }


def group_summary(df: pd.DataFrame, group_col: str, columns: list[str]) -> dict:
    result = {}
    for group, part in df.groupby(group_col, sort=False):
        result[str(group)] = {column: summary(part[column]) for column in columns}
    return result


def corr_pair(x: pd.Series, y: pd.Series) -> dict:
    pair = pd.concat([x, y], axis=1).dropna()
    if len(pair) < 3 or pair.iloc[:, 0].nunique() < 2 or pair.iloc[:, 1].nunique() < 2:
        return {"n": int(len(pair)), "pearson_r": None, "spearman_rho": None}
    return {
        "n": int(len(pair)),
        "pearson_r": float(pair.iloc[:, 0].corr(pair.iloc[:, 1], method="pearson")),
        "spearman_rho": float(pair.iloc[:, 0].corr(pair.iloc[:, 1], method="spearman")),
    }


def partial_corr(df: pd.DataFrame, x: str, y: str, controls: list[str]) -> dict:
    """Pearson partial correlation after linear residualisation.

    Categorical controls are one-hot encoded. This is descriptive only: with
    30 videos and five accounts it cannot identify a causal duration effect.
    """
    work = df[[x, y] + controls].copy()
    design_parts = [pd.Series(1.0, index=work.index, name="intercept")]
    for control in controls:
        if pd.api.types.is_numeric_dtype(work[control]):
            design_parts.append(work[control].astype(float).rename(control))
        else:
            dummies = pd.get_dummies(work[control], prefix=control, drop_first=True, dtype=float)
            design_parts.append(dummies)
    design = pd.concat(design_parts, axis=1).astype(float)
    residuals = {}
    for target in [x, y]:
        coef, *_ = np.linalg.lstsq(design.to_numpy(), work[target].astype(float).to_numpy(), rcond=None)
        residuals[target] = work[target].astype(float).to_numpy() - design.to_numpy() @ coef
    if np.std(residuals[x]) == 0 or np.std(residuals[y]) == 0:
        r = None
    else:
        r = float(np.corrcoef(residuals[x], residuals[y])[0, 1])
    return {"n": int(len(work)), "controls": controls, "partial_pearson_r": r}


def demeaned_corr(df: pd.DataFrame, x: str, y: str, group: str) -> dict:
    work = df[[group, x, y]].copy()
    for column in [x, y]:
        work[column] = work[column] - work.groupby(group)[column].transform("mean")
    return corr_pair(work[x], work[y])


def compare_groups(df: pd.DataFrame, mask: pd.Series, columns: list[str]) -> dict:
    inside = df[mask]
    outside = df[~mask]
    result = {"inside_n": int(len(inside)), "outside_n": int(len(outside)), "columns": {}}
    for column in columns:
        inside_mean = float(inside[column].mean())
        outside_mean = float(outside[column].mean())
        result["columns"][column] = {
            "inside": summary(inside[column]),
            "outside": summary(outside[column]),
            "mean_difference_pp_or_units": inside_mean - outside_mean,
            "mean_ratio": inside_mean / outside_mean if outside_mean else None,
            "median_difference": float(inside[column].median() - outside[column].median()),
        }
    return result


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_CSV)
    coding = pd.read_csv(CODING_CSV)
    if len(df) != 30 or df["槽位"].nunique() != 30:
        raise ValueError("Expected 30 unique slots in the main data table")
    if len(coding) != 30 or coding["槽位"].nunique() != 30:
        raise ValueError("Expected 30 unique slots in hook-coding-30.csv")

    # The main table's hook column is backfilled from the coding sheet. Fail
    # loudly if the two ever drift apart.
    merged = df.merge(
        coding,
        on="槽位",
        how="inner",
        suffixes=("", "_编码"),
        validate="one_to_one",
    )
    if not (merged["钩子类型"].fillna("") == merged["钩子类型_编码"].fillna("")).all():
        mismatch = merged.loc[
            merged["钩子类型"].fillna("") != merged["钩子类型_编码"].fillna(""),
            ["槽位", "钩子类型", "钩子类型_编码"],
        ]
        raise ValueError(f"Hook labels differ between CSVs:\n{mismatch}")
    df = merged.drop(columns=["钩子类型_编码"])

    df["类型大类"] = np.where(df["内容类型"].str.contains("横评"), "横评/专题", "单品/场景")
    for component in COMPONENTS:
        df[f"{component}率"] = df[component] / df["播放量"] * 100
    df["互动率"] = df[RATE_COLUMNS].sum(axis=1)
    df["弹幕率"] = df["弹幕"] / df["播放量"] * 100
    df["投币点赞比"] = df["投币"] / df["点赞"]
    df["时长分钟"] = df["时长（秒）"] / 60
    df["log10时长"] = np.log10(df["时长（秒）"])
    df["log10播放量"] = np.log10(df["播放量"])
    df["log10粉丝量"] = np.log10(df["账号粉丝量"])
    df["播放粉丝比"] = df["播放量"] / df["账号粉丝量"]
    df["日均播放"] = df["播放量"] / df["发布天数"]
    df["钩子主类"] = (
        df["钩子类型"]
        .str.split("+", regex=False)
        .str[0]
        .str.replace(r"^其他：.*$", "其他", regex=True)
    )
    df["互动率排名"] = df["互动率"].rank(ascending=False, method="min").astype(int)
    df["投币率排名"] = df["投币率"].rank(ascending=False, method="min").astype(int)
    return df


def sensitivity(df: pd.DataFrame) -> dict:
    scenarios = {
        "全部30条": df,
        "剔除槽位11-13（发布超过90天）": df[~df["槽位"].isin([11, 12, 13])],
        "剔除槽位29（类型待确认）": df[df["槽位"] != 29],
        "同时剔除11-13与29": df[~df["槽位"].isin([11, 12, 13, 29])],
        "剔除极客湾": df[df["账号"] != "极客湾"],
        "剔除极客湾且11-13与29": df[
            (df["账号"] != "极客湾") & (~df["槽位"].isin([11, 12, 13, 29]))
        ],
    }
    result = {}
    for name, part in scenarios.items():
        geek = part[part["账号"] == "极客湾"]
        others = part[part["账号"] != "极客湾"]
        horizontal = part[part["类型大类"] == "横评/专题"]
        single = part[part["类型大类"] == "单品/场景"]
        result[name] = {
            "n": int(len(part)),
            "极客湾互动率均值": float(geek["互动率"].mean()) if len(geek) else None,
            "其余账号互动率均值": float(others["互动率"].mean()) if len(others) else None,
            "极客湾投币率均值": float(geek["投币率"].mean()) if len(geek) else None,
            "其余账号投币率均值": float(others["投币率"].mean()) if len(others) else None,
            "横评互动率均值": float(horizontal["互动率"].mean()),
            "单品互动率均值": float(single["互动率"].mean()),
            "横评互动率中位数": float(horizontal["互动率"].median()),
            "单品互动率中位数": float(single["互动率"].median()),
            "时长_互动率": corr_pair(part["时长分钟"], part["互动率"]),
        }
    return result


def build_metrics(df: pd.DataFrame) -> dict:
    metrics: dict = {}
    metrics["样本结构"] = {
        "n": int(len(df)),
        "账号条数": df["账号"].value_counts().to_dict(),
        "类型条数": df["类型大类"].value_counts().to_dict(),
        "账号x类型": pd.crosstab(df["账号"], df["类型大类"]).to_dict(),
        "快照日期": sorted(df["快照日期"].unique().tolist()),
        "发布天数范围": [int(df["发布天数"].min()), int(df["发布天数"].max())],
    }

    metrics["逐条"] = df.sort_values("槽位")[
        [
            "槽位", "账号", "内容类型", "类型大类", "钩子类型", "钩子主类",
            "开场90秒明确要互动", "开场90秒成本价值证明", "时长分钟",
            "播放量", "发布天数", "账号粉丝量", "互动率", "点赞率", "投币率",
            "收藏率", "评论率", "分享率", "弹幕率", "投币点赞比",
            "互动率排名", "投币率排名", "播放粉丝比", "日均播放",
        ]
    ].to_dict("records")

    metrics["分账号"] = group_summary(
        df,
        "账号",
        ["互动率"] + RATE_COLUMNS + ["弹幕率", "投币点赞比", "播放量", "播放粉丝比", "时长分钟"],
    )
    metrics["分账号粉丝量"] = (
        df.groupby("账号")["账号粉丝量"].first().astype(int).to_dict()
    )

    geek_mask = df["账号"] == "极客湾"
    geek_compare = compare_groups(
        df, geek_mask, ["互动率"] + RATE_COLUMNS + ["弹幕率", "投币点赞比", "播放量"]
    )
    total_gap = geek_compare["columns"]["互动率"]["mean_difference_pp_or_units"]
    geek_compare["互动率均值差的构成"] = {
        component: {
            "差值百分点": geek_compare["columns"][f"{component}率"][
                "mean_difference_pp_or_units"
            ],
            "占总差比例": geek_compare["columns"][f"{component}率"][
                "mean_difference_pp_or_units"
            ]
            / total_gap,
        }
        for component in COMPONENTS
    }
    geek_compare["极客湾逐条排名"] = df.loc[
        geek_mask, ["槽位", "内容类型", "互动率", "互动率排名", "投币率", "投币率排名"]
    ].to_dict("records")
    metrics["极客湾与其余24条"] = geek_compare

    type_compare = compare_groups(
        df,
        df["类型大类"] == "横评/专题",
        ["互动率"] + RATE_COLUMNS + ["弹幕率", "时长分钟", "播放量"],
    )
    metrics["横评与单品_全池"] = type_compare
    metrics["横评与单品_剔除极客湾"] = compare_groups(
        df[~geek_mask],
        df.loc[~geek_mask, "类型大类"] == "横评/专题",
        ["互动率"] + RATE_COLUMNS + ["弹幕率", "时长分钟", "播放量"],
    )

    account_type = {}
    for account, part in df.groupby("账号", sort=False):
        horizontal = part[part["类型大类"] == "横评/专题"]
        single = part[part["类型大类"] == "单品/场景"]
        account_type[account] = {
            "横评": {
                "槽位": horizontal["槽位"].astype(int).tolist(),
                "互动率": summary(horizontal["互动率"]),
                "投币率": summary(horizontal["投币率"]),
                "收藏率": summary(horizontal["收藏率"]),
                "时长分钟": summary(horizontal["时长分钟"]),
            },
            "单品": {
                "槽位": single["槽位"].astype(int).tolist(),
                "互动率": summary(single["互动率"]),
                "投币率": summary(single["投币率"]),
                "收藏率": summary(single["收藏率"]),
                "时长分钟": summary(single["时长分钟"]),
            },
            "横评减单品_互动率均值差": float(
                horizontal["互动率"].mean() - single["互动率"].mean()
            ),
            "横评减单品_互动率中位数差": float(
                horizontal["互动率"].median() - single["互动率"].median()
            ),
            "横评减单品_投币率均值差": float(
                horizontal["投币率"].mean() - single["投币率"].mean()
            ),
            "横评减单品_收藏率均值差": float(
                horizontal["收藏率"].mean() - single["收藏率"].mean()
            ),
        }
    metrics["账号内横评与单品"] = account_type
    diffs = [value["横评减单品_互动率均值差"] for value in account_type.values()]
    metrics["账号内类型差汇总"] = {
        "横评均值更高的账号数": int(sum(diff > 0 for diff in diffs)),
        "单品均值更高的账号数": int(sum(diff < 0 for diff in diffs)),
        "五账号差值平均": float(np.mean(diffs)),
        "五账号差值中位数": float(np.median(diffs)),
    }

    metrics["时长关系"] = {
        "全池_时长分钟_互动率": corr_pair(df["时长分钟"], df["互动率"]),
        "全池_log时长_互动率": corr_pair(df["log10时长"], df["互动率"]),
        "全池_时长分钟_投币率": corr_pair(df["时长分钟"], df["投币率"]),
        "横评内": corr_pair(
            df.loc[df["类型大类"] == "横评/专题", "时长分钟"],
            df.loc[df["类型大类"] == "横评/专题", "互动率"],
        ),
        "单品内": corr_pair(
            df.loc[df["类型大类"] == "单品/场景", "时长分钟"],
            df.loc[df["类型大类"] == "单品/场景", "互动率"],
        ),
        "剔除极客湾": corr_pair(
            df.loc[~geek_mask, "时长分钟"], df.loc[~geek_mask, "互动率"]
        ),
        "剔除极客湾且横评内": corr_pair(
            df.loc[(~geek_mask) & (df["类型大类"] == "横评/专题"), "时长分钟"],
            df.loc[(~geek_mask) & (df["类型大类"] == "横评/专题"), "互动率"],
        ),
        "剔除极客湾且单品内": corr_pair(
            df.loc[(~geek_mask) & (df["类型大类"] == "单品/场景"), "时长分钟"],
            df.loc[(~geek_mask) & (df["类型大类"] == "单品/场景"), "互动率"],
        ),
        "控制类型偏相关": partial_corr(df, "log10时长", "互动率", ["类型大类"]),
        "控制账号偏相关": partial_corr(df, "log10时长", "互动率", ["账号"]),
        "控制账号与类型偏相关": partial_corr(
            df, "log10时长", "互动率", ["账号", "类型大类"]
        ),
        "账号内去均值相关": demeaned_corr(df, "log10时长", "互动率", "账号"),
        "类型内去均值相关": demeaned_corr(df, "log10时长", "互动率", "类型大类"),
        "时长分组": group_summary(
            df.assign(
                时长组=pd.cut(
                    df["时长分钟"],
                    bins=[0, 10, 15, 20, 30, np.inf],
                    labels=["≤10分钟", "10–15分钟", "15–20分钟", "20–30分钟", ">30分钟"],
                )
            ),
            "时长组",
            ["互动率", "投币率"],
        ),
        "长单品_gt20": summary(
            df.loc[(df["类型大类"] == "单品/场景") & (df["时长分钟"] > 20), "互动率"]
        ),
        "短横评_lt15": summary(
            df.loc[(df["类型大类"] == "横评/专题") & (df["时长分钟"] < 15), "互动率"]
        ),
        "长单品槽位": df.loc[
            (df["类型大类"] == "单品/场景") & (df["时长分钟"] > 20), "槽位"
        ].astype(int).tolist(),
        "短横评槽位": df.loc[
            (df["类型大类"] == "横评/专题") & (df["时长分钟"] < 15), "槽位"
        ].astype(int).tolist(),
    }

    metrics["钩子"] = {
        "精确标签": group_summary(df, "钩子类型", ["互动率", "投币率", "播放量"]),
        "主类": group_summary(df, "钩子主类", ["互动率", "投币率", "播放量"]),
        "主类_剔除极客湾": group_summary(
            df[~geek_mask], "钩子主类", ["互动率", "投币率", "播放量"]
        ),
        "主类槽位": {
            str(hook): part["槽位"].astype(int).tolist()
            for hook, part in df.groupby("钩子主类", sort=False)
        },
    }

    cta_mask = df["开场90秒明确要互动"] == "是"
    metrics["开场要互动"] = {
        "是_槽位": df.loc[cta_mask, "槽位"].astype(int).tolist(),
        "否_槽位": df.loc[~cta_mask, "槽位"].astype(int).tolist(),
        "全池比较": compare_groups(
            df, cta_mask, ["互动率", "投币率", "点赞率", "收藏率", "评论率"]
        ),
        "剔除极客湾比较": compare_groups(
            df[~geek_mask],
            cta_mask[~geek_mask],
            ["互动率", "投币率", "点赞率", "收藏率", "评论率"],
        ),
        "逐条": df.loc[
            cta_mask,
            ["槽位", "账号", "类型大类", "要互动类型与时间", "互动率", "投币率"],
        ].to_dict("records"),
    }

    metrics["开场成本价值证明"] = {
        "全池": group_summary(
            df, "开场90秒成本价值证明", ["互动率", "投币率", "点赞率", "收藏率"]
        ),
        "剔除极客湾": group_summary(
            df[~geek_mask],
            "开场90秒成本价值证明",
            ["互动率", "投币率", "点赞率", "收藏率"],
        ),
        "槽位": {
            str(level): part["槽位"].astype(int).tolist()
            for level, part in df.groupby("开场90秒成本价值证明", sort=False)
        },
        "强证明逐条": df.loc[
            df["开场90秒成本价值证明"] == "强",
            ["槽位", "账号", "类型大类", "成本价值证明证据", "互动率", "投币率"],
        ].to_dict("records"),
    }

    metrics["要互动与成本证明交叉"] = {
        "槽位": {
            f"{cta}|{level}": part["槽位"].astype(int).tolist()
            for (cta, level), part in df.groupby(
                ["开场90秒明确要互动", "开场90秒成本价值证明"], sort=False
            )
        },
        "分组": group_summary(
            df.assign(
                交叉组=df["开场90秒明确要互动"]
                + "要互动|"
                + df["开场90秒成本价值证明"]
                + "证明"
            ),
            "交叉组",
            ["互动率", "投币率", "点赞率", "收藏率"],
        ),
        "要互动账号分布": df.loc[cta_mask, "账号"].value_counts().to_dict(),
        "强证明账号分布": df.loc[
            df["开场90秒成本价值证明"] == "强", "账号"
        ].value_counts().to_dict(),
    }

    account_level = (
        df.groupby("账号")
        .agg(
            粉丝量=("账号粉丝量", "first"),
            平均播放=("播放量", "mean"),
            中位播放=("播放量", "median"),
            平均互动率=("互动率", "mean"),
            中位互动率=("互动率", "median"),
            平均投币率=("投币率", "mean"),
            平均播放粉丝比=("播放粉丝比", "mean"),
            中位播放粉丝比=("播放粉丝比", "median"),
        )
        .reset_index()
    )
    account_level["log10粉丝量"] = np.log10(account_level["粉丝量"])
    account_level["log10平均播放"] = np.log10(account_level["平均播放"])
    metrics["粉丝量"] = {
        "账号层逐行": account_level.to_dict("records"),
        "账号层_log粉丝_log平均播放": corr_pair(
            account_level["log10粉丝量"], account_level["log10平均播放"]
        ),
        "账号层_log粉丝_平均互动率": corr_pair(
            account_level["log10粉丝量"], account_level["平均互动率"]
        ),
        "账号层_log粉丝_平均投币率": corr_pair(
            account_level["log10粉丝量"], account_level["平均投币率"]
        ),
        "视频层_粉丝_播放": corr_pair(df["账号粉丝量"], df["播放量"]),
        "视频层_log粉丝_log播放": corr_pair(df["log10粉丝量"], df["log10播放量"]),
        "视频层_粉丝_互动率": corr_pair(df["账号粉丝量"], df["互动率"]),
        "视频层_log粉丝_互动率": corr_pair(df["log10粉丝量"], df["互动率"]),
        "视频层_粉丝_投币率": corr_pair(df["账号粉丝量"], df["投币率"]),
        "剔除极客湾视频层_log粉丝_互动率": corr_pair(
            df.loc[~geek_mask, "log10粉丝量"], df.loc[~geek_mask, "互动率"]
        ),
    }

    age_bins = pd.cut(
        df["发布天数"],
        bins=[0, 14, 30, 60, np.inf],
        labels=["≤14天", "15–30天", "31–60天", ">60天"],
    )
    metrics["发布天数"] = {
        "与播放量": corr_pair(df["发布天数"], df["播放量"]),
        "与log播放量": corr_pair(df["发布天数"], df["log10播放量"]),
        "与互动率": corr_pair(df["发布天数"], df["互动率"]),
        "与投币率": corr_pair(df["发布天数"], df["投币率"]),
        "账号内去均值_互动率": demeaned_corr(df, "发布天数", "互动率", "账号"),
        "账号内去均值_log播放": demeaned_corr(df, "发布天数", "log10播放量", "账号"),
        "分组": group_summary(
            df.assign(发布天数组=age_bins),
            "发布天数组",
            ["播放量", "日均播放", "互动率", "投币率"],
        ),
        "超过90天槽位": df.loc[df["发布天数"] > 90, "槽位"].astype(int).tolist(),
    }

    first10 = df[df["槽位"] <= 10]
    metrics["前10条在统一快照下"] = {
        "极客湾互动率均值": float(
            first10.loc[first10["账号"] == "极客湾", "互动率"].mean()
        ),
        "其余8条互动率均值": float(
            first10.loc[first10["账号"] != "极客湾", "互动率"].mean()
        ),
        "极客湾投币率均值": float(
            first10.loc[first10["账号"] == "极客湾", "投币率"].mean()
        ),
        "其余8条投币率均值": float(
            first10.loc[first10["账号"] != "极客湾", "投币率"].mean()
        ),
        "横评互动率均值": float(
            first10.loc[first10["类型大类"] == "横评/专题", "互动率"].mean()
        ),
        "单品互动率均值": float(
            first10.loc[first10["类型大类"] == "单品/场景", "互动率"].mean()
        ),
        "非极客湾横评互动率均值": float(
            first10.loc[
                (first10["账号"] != "极客湾")
                & (first10["类型大类"] == "横评/专题"),
                "互动率",
            ].mean()
        ),
        "时长互动率相关": corr_pair(first10["时长分钟"], first10["互动率"]),
    }

    metrics["敏感性"] = sensitivity(df)
    metrics["评论率最高"] = df.nlargest(5, "评论率")[
        ["槽位", "账号", "评论率", "互动率", "播放量"]
    ].to_dict("records")
    metrics["弹幕率最高"] = df.nlargest(5, "弹幕率")[
        ["槽位", "账号", "弹幕率", "互动率", "播放量"]
    ].to_dict("records")
    return clean(metrics)


def draw_chart(df: pd.DataFrame) -> None:
    plt.rcParams["font.family"] = "Noto Sans CJK SC"
    plt.rcParams["axes.unicode_minus"] = False

    plot = df.sort_values("互动率", ascending=True).copy()
    labels = [
        f"{row.账号} #{int(row.槽位)} {'横' if row.类型大类.startswith('横') else '单'}"
        for row in plot.itertuples()
    ]
    fig, ax = plt.subplots(figsize=(12, 10.5))
    y = np.arange(len(plot))
    ax.barh(y, plot["互动率"], color="#D9E6F7", height=0.68, label="互动率")
    ax.barh(y, plot["投币率"], color="#E4572E", height=0.68, label="其中投币率")
    ax.set_yticks(y, labels, fontsize=10)
    ax.set_xlabel("占播放量 %", fontsize=11)
    ax.set_title("B站3C对标30条：互动率与投币率", loc="left", fontsize=17, fontweight="bold")
    ax.set_xlim(0, max(27, plot["互动率"].max() * 1.12))
    ax.grid(axis="x", color="#E5E5E5", linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("#333333")
    ax.tick_params(axis="x", labelsize=10)
    ax.tick_params(axis="y", length=0)
    for yi, value in zip(y, plot["互动率"]):
        ax.text(value + 0.35, yi, f"{value:.2f}%", va="center", fontsize=9.5)
    ax.legend(frameon=False, loc="lower right", fontsize=10.5)
    fig.text(
        0.01,
        0.008,
        "口径：互动率=（点赞+投币+收藏+评论+分享）/播放量；弹幕不计入。横=横评/专题，单=单品/场景。2026-12-12统一快照。",
        fontsize=9,
        color="#555555",
    )
    fig.tight_layout(rect=(0, 0.025, 1, 1))
    CHART_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(CHART_PNG, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    df = load_data()
    metrics = build_metrics(df)
    METRICS_JSON.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    draw_chart(df)
    print(f"Wrote {METRICS_JSON}")
    print(f"Wrote {CHART_PNG}")
    print(
        "Geekwan vs others interaction mean:",
        metrics["极客湾与其余24条"]["columns"]["互动率"]["inside"]["mean"],
        metrics["极客湾与其余24条"]["columns"]["互动率"]["outside"]["mean"],
    )
    print(
        "Horizontal vs single interaction mean/median:",
        metrics["横评与单品_全池"]["columns"]["互动率"]["inside"]["mean"],
        metrics["横评与单品_全池"]["columns"]["互动率"]["outside"]["mean"],
        metrics["横评与单品_全池"]["columns"]["互动率"]["inside"]["median"],
        metrics["横评与单品_全池"]["columns"]["互动率"]["outside"]["median"],
    )


if __name__ == "__main__":
    main()
