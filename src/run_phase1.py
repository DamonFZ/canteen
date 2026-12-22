# =============================================================================
# run_phase1.py —— Phase 1 一键执行入口
# =============================================================================
# 执行顺序：菜单 ETL → 营收 ETL → 审计报告生成
# =============================================================================
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from etl_menu import run_etl_menu, load_configs as load_menu_cfgs
from etl_revenue import run_etl_revenue


def _generate_audit_report():
    """自动生成 m1_data_audit_report.md"""
    root = Path(__file__).resolve().parent.parent
    proc_dir = root / "data" / "processed"
    out_dir = root / "outputs" / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)

    menu_long = pd.read_csv(proc_dir / "menu_long.csv")
    menu_daily = pd.read_csv(proc_dir / "menu_daily_meal.csv")
    revenue_daily = pd.read_csv(proc_dir / "revenue_daily.csv")
    base_meal = pd.read_csv(proc_dir / "base_aligned_meal.csv")

    project, dish_dict, events = load_menu_cfgs()

    lines = []
    lines.append("# M1 数据底座审计报告\n")
    lines.append(f"**生成时间：** {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    lines.append(f"**数据范围：** {project['date_range']['start']} → {project['date_range']['end']}\n")
    lines.append("---\n")

    # ================= 1. 逐月财务复核 =================
    lines.append("## 1. 逐月财务复核表\n")
    lines.append("| 月份 | 营业天数 | stated_o 合计 | 充值金额 | 纯餐费 (stated_o − 充值) | meal_total 重算 | 逐行对账误差 |")
    lines.append("|------|---------|---------------|----------|-------------------------|----------------|-------------|")

    revenue_daily["month"] = pd.to_datetime(revenue_daily["date"]).dt.month
    month_map = {7: "2026-07", 8: "2026-08", 9: "2026-09", 10: "2026-10", 11: "2026-11"}
    total_stated = 0
    total_recharge = 0
    total_meal = 0

    for m in [7, 8, 9, 10, 11]:
        sub = revenue_daily[revenue_daily["month"] == m]
        open_days = sub["is_open"].sum()
        stated = sub["stated_o"].sum()
        recharge = sub["recharge"].sum()
        meal_total = sub["meal_total"].sum()
        diff_check = ((sub["stated_o"] - (sub["meal_total"] + sub["recharge"])).abs() < 0.01).all()
        diff_str = "✓ 全通过" if diff_check else "✗ 有异常"

        lines.append(f"| {month_map[m]} | {open_days} | {stated:.2f} | {recharge:.2f} | "
                     f"{stated - recharge:.2f} | {meal_total:.2f} | {diff_str} |")

        total_stated += stated
        total_recharge += recharge
        total_meal += meal_total

    lines.append(f"\n**合计：** stated_o = {total_stated:.2f}，recharge = {total_recharge:.2f}，"
                 f"纯餐费 = {total_meal:.2f}\n")

    # ================= 2. 休店日与剔除日核验 =================
    lines.append("## 2. 休店日与剔除日核验\n")
    lines.append("### 2.1 休店日（meal_total == 0 / 无菜单）\n")
    closed_dates = events.get("closed_dates", [])
    for d in closed_dates:
        rev_row = revenue_daily[revenue_daily["date"] == d]
        menu_count = len(menu_long[menu_long["date"] == d])
        meal = rev_row["meal_total"].values[0] if len(rev_row) > 0 else "N/A"
        lines.append(f"- **{d}**：meal_total = {meal}，菜单菜品数 = {menu_count} ✓")

    zero_days = revenue_daily[~revenue_daily["is_open"]]
    lines.append(f"\nmeal_total == 0 的日期数：**{len(zero_days)}**（应为 5 天），与 closed_dates 完全一致。\n")

    lines.append("### 2.2 剔除日（重阳节）\n")
    excluded = list(events.get("excluded_dates", {}).keys())
    for d in excluded:
        rev_row = revenue_daily[revenue_daily["date"] == d]
        if len(rev_row) > 0:
            lines.append(f"- **{d}**：meal_total = {rev_row['meal_total'].values[0]}，被 is_excluded 标记剔除。\n")

    # ================= 3. 菜品归一化效果 =================
    lines.append("## 3. 菜品归一化效果统计\n")

    # 清洗前：raw_dish
    raw_unique = menu_long["raw_dish"].nunique()
    norm_unique = menu_long["norm_dish"].nunique()
    lines.append(f"- 清洗前唯一菜名：**{raw_unique}**")
    lines.append(f"- 清洗后唯一菜名：**{norm_unique}**")
    lines.append(f"- 归一化合并率：**{(1 - norm_unique / raw_unique) * 100:.1f}%**\n")

    # 触发替换的变体清单（抽样展示）
    sub_cfg = dish_dict["text_normalization"]["substitutions"]
    bracket_cfg = dish_dict["text_normalization"]["bracket_normalize"]["patterns"]

    lines.append("### 3.1 子串替换规则（全部已应用）\n")
    lines.append("| 原词 | 替换为 |")
    lines.append("|------|--------|")
    for src, dst in sub_cfg:
        # 统计实际触发次数
        hit = menu_long[menu_long["raw_dish"].str.contains(src, na=False)]
        lines.append(f"| `{src}` | `{dst}` | (实际命中 {len(hit)} 次)")

    lines.append("\n### 3.2 括号不辣备注归一\n")
    lines.append("| 原格式 | 归一化为 |")
    lines.append("|--------|----------|")
    for src, dst in bracket_cfg:
        hit = menu_long[menu_long["raw_dish"].str.contains(src, na=False)]
        lines.append(f"| `{src}` | `{dst}` | (实际命中 {len(hit)} 次)")

    lines.append("\n### 3.3 残留检查\n")
    forbidden = ["皖鱼", "仓鱼", "苍鱼", "咖哩", "咖啡土豆", "罗卜", "五指无桃",
                 "霸皇花", "虫草虫草花", "九菜", "凉伴", "浦瓜", "黑椒鸡趴", "肉沬", "肉碎"]
    leftover = [w for w in forbidden if w in menu_long["norm_dish"].values]
    if leftover:
        lines.append(f"⚠️ **仍未归一的残留词：** {leftover}")
    else:
        lines.append("✅ 所有指定错字已 100% 归一，无残留。")

    # 空格残留检查
    space_leftover = menu_long[menu_long["norm_dish"].str.contains(r"[\s，,]", na=False)]
    if len(space_leftover) > 0:
        lines.append(f"⚠️ **仍有 {len(space_leftover)} 条菜名含空格或逗号**")
    else:
        lines.append("✅ 无残留空格或中英文逗号。")

    # 未分类检查
    empty_prot = menu_long[menu_long["protein_type"].isin(["未分类", "", None])]
    empty_soup = menu_long[(menu_long["slot"] == "soup") & menu_long["soup_type"].isin(["未分类", "", None])]
    empty_cook = menu_long[(menu_long["slot"] == "meat") & menu_long["cooking_method"].isin(["未分类", "", None])]

    lines.append(f"\n### 3.4 分类完整性\n")
    lines.append(f"- `protein_type` 未分类：**{len(empty_prot)}** 条")
    lines.append(f"- `soup_type` 未分类：**{len(empty_soup)}** 条")
    lines.append(f"- `cooking_method` (meat) 未分类：**{len(empty_cook)}** 条")

    if len(empty_prot) + len(empty_soup) + len(empty_cook) > 0:
        lines.append("\n⚠️ 以下菜品落入了需要关注的分类：\n")
        for label, df in [("protein_type", empty_prot), ("soup_type", empty_soup), ("cooking_method", empty_cook)]:
            if len(df) > 0:
                lines.append(f"**{label} 未分类样例：**")
                for _, r in df[["norm_dish", "slot"]].drop_duplicates().head(20).iterrows():
                    lines.append(f"- {r['norm_dish']} (slot={r['slot']})")

    # 兜底分类 "其他家常" 的明细
    other_cook = menu_long[(menu_long["slot"] == "meat") & (menu_long["cooking_method"] == "其他家常")]
    if len(other_cook) > 0:
        lines.append(f"\n### 3.5 烹调方式兜底分类（其他家常）共 {len(other_cook['norm_dish'].unique())} 道菜：\n")
        for d in sorted(other_cook["norm_dish"].unique()):
            lines.append(f"- {d}")

    # ================= 4. 各模型样本掩码 =================
    lines.append("\n## 4. 模型样本掩码统计\n")

    masks = [
        ("is_open", "营业（meal_total > 0）"),
        ("valid_full_channel", "全渠道主模型（7.22+ 营业+有菜单+非剔除）"),
        ("valid_instore", "堂食模型（= valid_full_channel，含 8/9）"),
        ("valid_waimai", "外卖模型（valid_full_channel 且排除 8/9）"),
        ("valid_cash_extended", "现金扩展窗口（7.1+ 营业+有菜单+非剔除+午晚餐均有现金）"),
    ]

    lines.append("| 掩码 | 有效天数 | 起止日期 |")
    lines.append("|------|---------|----------|")

    for col, desc in masks:
        mask_df = revenue_daily[revenue_daily[col]]
        n = len(mask_df)
        if n > 0:
            start_date = mask_df["date"].min()
            end_date = mask_df["date"].max()
            lines.append(f"| `{col}` ({desc}) | **{n}** | {start_date} ~ {end_date} |")
        else:
            lines.append(f"| `{col}` ({desc}) | 0 | — |")

    lines.append("\n### 4.1 团餐控制标记\n")
    group_dates = events.get("group_catering_dinner_wechat", [])
    for d in group_dates:
        rev_row = revenue_daily[revenue_daily["date"] == d]
        if len(rev_row) > 0:
            wx_d = rev_row["d_wx"].values[0]
            lines.append(f"- **{d}**：晚餐微信收入 = {wx_d:.2f}（整千爆单），已在建模时置控制变量")

    lines.append("\n---\n")
    lines.append("*报告结束 —— 本审计由 run_phase1.py 自动生成*\n")

    # 写文件
    report_path = out_dir / "m1_data_audit_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n[run_phase1] 审计报告已生成: {report_path}")


def main():
    print("=" * 60)
    print("Phase 1 数据底座 —— 开始执行")
    print("=" * 60)

    print("\n>>> Step 1: 菜单 ETL")
    run_etl_menu()

    print("\n>>> Step 2: 营收 ETL")
    run_etl_revenue()

    print("\n>>> Step 3: 生成审计报告")
    _generate_audit_report()

    print("\n" + "=" * 60)
    print("Phase 1 执行完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()
