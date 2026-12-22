# =============================================================================
# etl_revenue.py —— 营收表动态表头解析、去充值、样本掩码生成
# =============================================================================
# 核心设计：
#   - 动态读取 row 4 定位 "充值" / "收入合计" 列
#   - 动态读取 row 5 定位 "现金/微信/支付宝/满客宝/外卖" 各渠道列
#   - 7-9 月有支付宝列；10-11 月无支付宝且外卖位置变了（微信之后）
#   - 所有 None/NaN 当作 0 处理
#   - 纯餐费 = 收入合计 - 充值（彻底剥离充值）
# =============================================================================
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml
import numpy as np
import pandas as pd
from openpyxl import load_workbook


def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def load_configs():
    root = _project_root()
    with open(root / "config" / "project.yaml", "r", encoding="utf-8") as f:
        project = yaml.safe_load(f)
    with open(root / "config" / "special_events.yaml", "r", encoding="utf-8") as f:
        events = yaml.safe_load(f)
    return project, events


def _safe_num(val) -> float:
    """把 openpyxl 返回的值转为 float（None/NaN → 0）"""
    if val is None:
        return 0.0
    if isinstance(val, (int, float)):
        return float(val)
    return 0.0


def _parse_revenue_sheet(ws) -> List[Dict]:
    """
    解析单张营收 Sheet（7-11月）。
    返回每日行记录列表。
    """
    # ---- Step 1: 读取 row 4 和 row 5 做表头映射 ----
    max_col = ws.max_column

    # row 4: 找 "充值" 和 "收入合计"
    recharge_col = None
    stated_col = None
    for c in range(1, max_col + 1):
        cell_val = ws.cell(row=4, column=c).value
        if cell_val is not None:
            sv = str(cell_val).strip()
            if recharge_col is None and "充值" in sv:
                recharge_col = c
            if stated_col is None and ("收入合计" in sv or "合计" in sv):
                stated_col = c

    # row 5: 找所有渠道列
    channel_cols: Dict[str, List[int]] = {  # {渠道名: [午餐col, 晚餐col]}
        "现金": [],
        "微信": [],
        "支付宝": [],
        "满客宝": [],
        "外卖": [],
    }
    for c in range(1, max_col + 1):
        cell_val = ws.cell(row=5, column=c).value
        if cell_val is not None:
            sv = str(cell_val).strip()
            for ch_name in channel_cols:
                if sv == ch_name:
                    channel_cols[ch_name].append(c)

    # 每个渠道应该有恰好 0 或 2 个列（午餐+晚餐）
    # 10/11 月支付宝列不存在，channel_cols["支付宝"] 会是空列表
    # 午餐在前，晚餐在后（按列序自然分隔）
    col_map: Dict[str, int] = {}  # {"l_cash": col, "d_cash": col, ...}
    for ch_name, cols in channel_cols.items():
        if len(cols) == 2:
            col_map[f"l_{ch_name}"] = cols[0]
            col_map[f"d_{ch_name}"] = cols[1]
        elif len(cols) == 1:
            # 理论上不该出现，打印告警
            print(f"  [WARN] 渠道 {ch_name} 在 Sheet 中只有 1 列: {cols}")

    if recharge_col is None:
        print(f"  [WARN] 未找到充值列 (row 4)")
    if stated_col is None:
        print(f"  [WARN] 未找到收入合计列 (row 4)")

    # ---- Step 2: 遍历数据行（row 6 到 max_row） ----
    rows_out = []
    for r in range(6, ws.max_row + 1):
        # C 列 = 日期 (col 3)
        dt_val = ws.cell(row=r, column=3).value
        if dt_val is None or not isinstance(dt_val, pd.Timestamp) and not hasattr(dt_val, "month"):
            # 可能是 datetime.datetime
            pass

        # 兼容 openpyxl 返回 datetime.datetime 或 pandas Timestamp
        try:
            if dt_val is None:
                continue
            if isinstance(dt_val, pd.Timestamp):
                dt = dt_val
            else:
                dt = pd.Timestamp(dt_val)
        except Exception:
            continue

        # 读取各渠道数值
        rec = {"date": dt.date().isoformat()}
        for prefix in ["l_", "d_"]:
            for ch in ["现金", "微信", "支付宝", "满客宝", "外卖"]:
                key = f"{prefix}{ch}"
                col = col_map.get(key)
                rec[key] = _safe_num(ws.cell(row=r, column=col).value) if col else 0.0

        rec["recharge"] = _safe_num(ws.cell(row=r, column=recharge_col).value) if recharge_col else 0.0
        rec["stated_o"] = _safe_num(ws.cell(row=r, column=stated_col).value) if stated_col else 0.0

        rows_out.append(rec)

    return rows_out


def run_etl_revenue() -> pd.DataFrame:
    """
    解析营收 Excel，输出 revenue_daily.csv 和 base_aligned_meal.csv。
    """
    project, events = load_configs()

    raw_path = _project_root() / project["raw_revenue_path"]
    proc_dir = _project_root() / project["processed_dir"]
    proc_dir.mkdir(parents=True, exist_ok=True)

    date_start = pd.Timestamp(project["date_range"]["start"])
    date_end = pd.Timestamp(project["date_range"]["end"])
    full_channel_start = pd.Timestamp(project["full_channel_start_date"])

    # 加载菜单（供 has_menu 对齐）
    menu_long_path = proc_dir / "menu_long.csv"
    menu_daily_path = proc_dir / "menu_daily_meal.csv"
    df_menu_long = pd.read_csv(menu_long_path)
    df_menu_daily = pd.read_csv(menu_daily_path)

    menu_dates = set(df_menu_long["date"].unique())

    # 加载特殊事件
    excluded = set(events.get("excluded_dates", {}).keys())
    closed = set(events.get("closed_dates", []))
    group_dinner = set(events.get("group_catering_dinner_wechat", []))
    waimai_invalid = set(events.get("waimai_invalid_dates", []))
    menu_copy_suspect = set(events.get("menu_copy_suspect_dates", {}).keys())

    # ---- 读取 5 个月 Sheet ----
    wb = load_workbook(str(raw_path), data_only=True)
    target_sheets = ["2026年7月", "2026年8月", "2026年9月", "2026年10月", "2026年11月"]

    all_rows: List[Dict] = []
    for sn in target_sheets:
        ws = wb[sn]
        print(f"\n[etl_revenue] 解析 Sheet: {sn}")
        rows = _parse_revenue_sheet(ws)
        print(f"  -> {len(rows)} 天数据")
        all_rows.extend(rows)

    df = pd.DataFrame(all_rows)

    # ---- 日期范围过滤 ----
    df["date_ts"] = pd.to_datetime(df["date"])
    df = df[(df["date_ts"] >= date_start) & (df["date_ts"] <= date_end)].copy()

    # ---- 重命名列 ----
    df = df.rename(columns={
        "l_现金": "l_cash", "l_微信": "l_wx", "l_支付宝": "l_ali",
        "l_满客宝": "l_mkb", "l_外卖": "l_waimai",
        "d_现金": "d_cash", "d_微信": "d_wx", "d_支付宝": "d_ali",
        "d_满客宝": "d_mkb", "d_外卖": "d_waimai",
    })

    # ---- 纯餐费重算 ----
    df["lunch_instore"] = df["l_cash"] + df["l_wx"] + df["l_ali"] + df["l_mkb"]
    df["lunch_waimai"] = df["l_waimai"]
    df["lunch_total"] = df["lunch_instore"] + df["lunch_waimai"]

    df["dinner_instore"] = df["d_cash"] + df["d_wx"] + df["d_ali"] + df["d_mkb"]
    df["dinner_waimai"] = df["d_waimai"]
    df["dinner_total"] = df["dinner_instore"] + df["dinner_waimai"]

    df["meal_total"] = df["lunch_total"] + df["dinner_total"]

    # ---- 掩码生成 ----
    df["is_open"] = df["meal_total"] > 0
    df["is_excluded"] = df["date"].isin(excluded)
    df["has_menu"] = df["date"].isin(menu_dates)
    df["is_closed"] = df["date"].isin(closed) | (~df["is_open"] & ~df["is_excluded"])

    # 注意：7.1-7.21 期间 is_open=True 但渠道不全，需纳入 full_channel 逻辑过滤
    df["valid_full_channel"] = (
        (df["date_ts"] >= full_channel_start)
        & df["is_open"]
        & ~df["is_excluded"]
        & df["has_menu"]
    )
    df["valid_instore"] = df["valid_full_channel"]  # 含 2026-08-09
    df["valid_waimai"] = df["valid_full_channel"] & ~df["date"].isin(waimai_invalid)
    df["valid_cash_extended"] = (
        (df["date_ts"] >= date_start)
        & df["is_open"]
        & ~df["is_excluded"]
        & df["has_menu"]
        & (df["l_cash"] > 0)
        & (df["d_cash"] > 0)
    )

    # ---- 事件标记 ----
    df["is_group_catering"] = df["date"].isin(group_dinner)
    df["is_suspect_spike"] = df["date"].isin(events.get("suspect_spikes", {}).keys())
    df["is_waimai_invalid"] = df["date"].isin(waimai_invalid)
    df["is_menu_copy_suspect"] = df["date"].isin(menu_copy_suspect)

    # ---- 输出 revenue_daily.csv ----
    df_out = df.drop(columns=["date_ts"]).sort_values("date").reset_index(drop=True)
    df_out.to_csv(proc_dir / "revenue_daily.csv", index=False, encoding="utf-8-sig")

    print(f"\n[etl_revenue] revenue_daily.csv: {len(df_out)} 行")
    print(f"  is_open=True: {df_out['is_open'].sum()}")
    print(f"  休店/零营收: {(~df_out['is_open']).sum()}")
    print(f"  stated_o 合计: {df_out['stated_o'].sum():.2f}")
    print(f"  recharge 合计: {df_out['recharge'].sum():.2f}")
    print(f"  meal_total 合计: {df_out['meal_total'].sum():.2f}")

    # ---- 生成 base_aligned_meal.csv（date × meal 粒度） ----
    # 仅保留营业且有菜单的记录（含 10/18 重阳节减配日，排除逻辑由模型掩码控制）
    df_aligned = df[df["is_open"] & df["has_menu"]].copy()

    meal_rows = []
    for _, r in df_aligned.iterrows():
        d = r["date"]
        # 午餐
        meal_rows.append({
            "date": d,
            "meal": "lunch",
            "l_cash": r["l_cash"], "l_wx": r["l_wx"], "l_ali": r["l_ali"],
            "l_mkb": r["l_mkb"], "l_waimai": r["l_waimai"],
            "lunch_instore": r["lunch_instore"],
            "lunch_waimai": r["lunch_waimai"],
            "lunch_total": r["lunch_total"],
            "d_cash": r["d_cash"], "d_wx": r["d_wx"], "d_ali": r["d_ali"],
            "d_mkb": r["d_mkb"], "d_waimai": r["d_waimai"],
            "dinner_instore": r["dinner_instore"],
            "dinner_waimai": r["dinner_waimai"],
            "dinner_total": r["dinner_total"],
            "meal_total": r["meal_total"],
            "recharge": r["recharge"],
            "stated_o": r["stated_o"],
            "valid_full_channel": r["valid_full_channel"],
            "valid_instore": r["valid_instore"],
            "valid_waimai": r["valid_waimai"],
            "valid_cash_extended": r["valid_cash_extended"],
            "is_group_catering_control": False,  # 午餐永远 False
            "is_suspect_spike": r["is_suspect_spike"],
            "is_waimai_invalid": r["is_waimai_invalid"],
        })
        # 晚餐
        meal_rows.append({
            "date": d,
            "meal": "dinner",
            "l_cash": r["l_cash"], "l_wx": r["l_wx"], "l_ali": r["l_ali"],
            "l_mkb": r["l_mkb"], "l_waimai": r["l_waimai"],
            "lunch_instore": r["lunch_instore"],
            "lunch_waimai": r["lunch_waimai"],
            "lunch_total": r["lunch_total"],
            "d_cash": r["d_cash"], "d_wx": r["d_wx"], "d_ali": r["d_ali"],
            "d_mkb": r["d_mkb"], "d_waimai": r["d_waimai"],
            "dinner_instore": r["dinner_instore"],
            "dinner_waimai": r["dinner_waimai"],
            "dinner_total": r["dinner_total"],
            "meal_total": r["meal_total"],
            "recharge": r["recharge"],
            "stated_o": r["stated_o"],
            "valid_full_channel": r["valid_full_channel"],
            "valid_instore": r["valid_instore"],
            "valid_waimai": r["valid_waimai"],
            "valid_cash_extended": r["valid_cash_extended"],
            "is_group_catering_control": d in group_dinner,  # 团餐日且晚餐 → True
            "is_suspect_spike": r["is_suspect_spike"],
            "is_waimai_invalid": r["is_waimai_invalid"],
        })

    df_meal = pd.DataFrame(meal_rows)
    df_meal = df_meal.sort_values(["date", "meal"]).reset_index(drop=True)
    df_meal.to_csv(proc_dir / "base_aligned_meal.csv", index=False, encoding="utf-8-sig")

    print(f"\n[etl_revenue] base_aligned_meal.csv: {len(df_meal)} 行 "
          f"({len(df_meal)//2} 天 × 2 餐)")
    print(f"  valid_full_channel=True 餐数: {df_meal['valid_full_channel'].sum()} "
          f"(== 天数: {df_meal[df_meal['valid_full_channel'] & (df_meal['meal']=='lunch')].shape[0]})")
    print(f"  valid_waimai=True 餐数: {df_meal['valid_waimai'].sum()}")
    print(f"  is_group_catering_control=True: {df_meal['is_group_catering_control'].sum()} 行")

    return df


if __name__ == "__main__":
    run_etl_revenue()
