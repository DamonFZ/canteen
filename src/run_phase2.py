# =============================================================================
# run_phase2.py —— Phase 2 一键执行与审计报告生成
# =============================================================================
# 顺序：天气拉取 → 特征构建 → 审计报告
# =============================================================================
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fetch_weather import run_weather
from build_features import run_build_features


def _generate_audit_report(weather, cal_df, mf, master, high_freq_list):
    root = Path(__file__).resolve().parent.parent
    proc_dir = root / "data" / "processed"
    out_dir = root / "outputs" / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)

    import pandas as pd

    lines = []
    lines.append("# M2 特征工程审计报告\n")
    lines.append(f"**生成时间：** {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    lines.append("---\n")

    # ================= 1. Open-Meteo 天气 =================
    lines.append("## 1. Open-Meteo 天气覆盖与质量\n")
    lines.append("### 1.1 覆盖范围\n")
    lines.append(f"- 拉取范围: 2026-06-29 → 2026-11-30 (多 2 天保证温差不缺)")
    lines.append(f"- 缓存文件: `data/external/open_meteo_hourly_20260629_20261130.csv`")
    lines.append(f"- 有效餐段: {len(weather)} 行 ({weather['date'].nunique()} 天 × 2 餐)")
    lines.append(f"- 缺失值: **{weather.isna().sum().sum()}**\n")

    lines.append("### 1.2 雨量分级统计\n")
    rain_counts = weather["rain_level"].value_counts()
    lines.append("| 分级 | 餐次数 |")
    lines.append("|------|-------|")
    for lvl, cnt in rain_counts.items():
        lines.append(f"| {lvl} | {cnt} |")
    lines.append("")

    lines.append("### 1.3 极端天气统计\n")
    lines.append(f"- 酷暑餐次 (高温或体感>=36°C): **{weather['is_heatwave'].sum()}**")
    lines.append(f"- 冷空气骤降餐次 (ΔT<=-3°C): **{weather['is_cold_drop'].sum()}**\n")

    lines.append("### 1.4 雨量 Top 5 餐段\n")
    top5 = weather.nlargest(5, "rain_window_mm")[["date", "meal", "rain_window_mm",
                                                   "rain_max_1h_mm", "temp_window_mean"]]
    lines.append("| 日期 | 餐段 | 窗口降水(mm) | 1h最大(mm/h) | 气温均值(°C) |")
    lines.append("|------|------|-------------|-------------|-------------|")
    for _, r in top5.iterrows():
        lines.append(f"| {r['date']} | {r['meal']} | {r['rain_window_mm']:.2f} | "
                     f"{r['rain_max_1h_mm']:.2f} | {r['temp_window_mean']:.1f} |")
    lines.append("")

    # ================= 2. 日历/农历 =================
    lines.append("## 2. 日历/农历分布\n")

    lines.append("### 2.1 农历锚点验证\n")
    anchor_rows = cal_df[cal_df["date"].isin(["2026-09-25", "2026-10-18"])]
    for _, r in anchor_rows.iterrows():
        expected = "中秋" if r["date"] == "2026-09-25" else "重阳"
        status = "✓" if (r["lunar_month"] == 8 and r["lunar_day"] == 15 and r["date"] == "2026-09-25") or \
                        (r["lunar_month"] == 9 and r["lunar_day"] == 9 and r["date"] == "2026-10-18") else "✗"
        lines.append(f"- {r['date']} → 农历 {r['lunar_month']}月{r['lunar_day']}日 ({expected}) {status}")
    lines.append("")

    lines.append("### 2.2 农历初一/十五\n")
    lunar_15 = cal_df[cal_df["is_lunar_1_or_15"]][["date", "lunar_month", "lunar_day"]]
    for _, r in lunar_15.iterrows():
        lines.append(f"- {r['date']} 农历 {r['lunar_month']}月{r['lunar_day']}日")
    lines.append("")

    lines.append("### 2.3 工作日/周末/假期分布\n")
    lines.append(f"- 工作日天数: **{cal_df['is_workday'].sum()}**")
    lines.append(f"- 周末天数: **{cal_df['is_weekend_cal'].sum()}**")
    lines.append(f"- 法定假期天数: **{cal_df['is_statutory_holiday'].sum()}**")
    lines.append(f"- 补班天数: **{cal_df['is_makeup_workday'].sum()}**")
    lines.append(f"- 暑期 (7-8月): **{cal_df['is_summer_vacation'].sum()}** 天")
    lines.append("")

    # ================= 3. 菜单特征摘要 =================
    lines.append("## 3. 菜单特征分布\n")

    lines.append("### 3.1 硬菜统计\n")
    lines.append(f"- 主窗口内 (午+晚各 127 餐): hero_count 分布")
    # 午餐 vs 晚餐
    for meal in ["lunch", "dinner"]:
        sub = mf[mf["meal"] == meal]
        lines.append(f"  - {meal}: 0硬菜={sub['is_zero_hero'].sum()}/{len(sub)} "
                     f"({sub['is_zero_hero'].mean()*100:.1f}%), "
                     f"≥2硬菜={sub['is_multi_hero'].sum()}/{len(sub)} "
                     f"({sub['is_multi_hero'].mean()*100:.1f}%)")
    lines.append("")

    lines.append("### 3.2 核心品类覆盖率\n")
    feat_cols = {
        "烧卤白切扒类": "has_roast_braised",
        "鲜鱼": "has_fresh_fish",
        "猪肉大荤": "has_big_pork",
        "酿菜": "has_stuffed_dish",
        "腊味火腿": "has_cured_meat",
        "稀有蛋白(牛/海鲜)": "has_rare_protein",
        "鸡鸭肉蒸焖": "has_poultry_stew_steam",
        "老火煲汤": "is_laohuo_soup",
        "鸡肉老火汤": "is_chicken_laohuo",
    }
    lines.append("| 特征 | 午覆盖率 | 晚覆盖率 |")
    lines.append("|------|---------|---------|")
    for label, col in feat_cols.items():
        lunch_rate = mf[mf["meal"] == "lunch"][col].mean() * 100
        dinner_rate = mf[mf["meal"] == "dinner"][col].mean() * 100
        lines.append(f"| {label} | {lunch_rate:.1f}% | {dinner_rate:.1f}% |")
    lines.append("")

    # ================= 4. 高频荤菜清单 =================
    lines.append("## 4. 高频荤菜 (主窗口内 meat 槽位出现 >=10 次)\n")
    lines.append(f"**共 {len(high_freq_list)} 道菜**\n")

    # 重算出现次数（用于排名）
    valid_dates = set(pd.read_csv(proc_dir / "revenue_daily.csv")["date"][
                          pd.read_csv(proc_dir / "revenue_daily.csv")["valid_full_channel"]])
    meat_all = pd.read_csv(proc_dir / "menu_long.csv")
    meat_window = meat_all[(meat_all["slot"] == "meat") &
                           (meat_all["date"].isin(valid_dates))]
    dish_counts = meat_window.groupby("norm_dish").size().reset_index(name="count")
    dish_counts = dish_counts[dish_counts["norm_dish"].isin(high_freq_list)]
    dish_counts = dish_counts.sort_values("count", ascending=False)

    lines.append("| 菜名 | 出现次数 |")
    lines.append("|------|---------|")
    for _, r in dish_counts.iterrows():
        lines.append(f"| {r['norm_dish']} | {r['count']} |")
    lines.append("")

    # ================= 5. 主宽表质量 =================
    lines.append("## 5. master_meal.csv 质量\n")
    lines.append(f"- **行数**: {len(master)}")
    lines.append(f"- **列数**: {len(master.columns)}")
    lines.append(f"- **零缺失值**: {master.isna().sum().sum() == 0}")
    lines.append(f"- `valid_full_channel=True`: {master['valid_full_channel'].sum()} 行")
    lines.append(f"- `valid_waimai=True`: {master['valid_waimai'].sum()} 行")
    lines.append("")

    lines.append("---\n")
    lines.append("*报告结束 —— 本审计由 run_phase2.py 自动生成*\n")

    report_path = out_dir / "m2_feature_audit_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n[run_phase2] M2 审计报告已生成: {report_path}")


def main():
    print("=" * 60)
    print("Phase 2 特征工程 —— 开始执行")
    print("=" * 60)

    print("\n>>> Step 1: Open-Meteo 天气拉取")
    weather = run_weather(force_refresh=False)

    print("\n>>> Step 2: 日历/农历 + 菜单特征 + 主宽表")
    result = run_build_features()

    print("\n>>> Step 3: M2 审计报告")
    _generate_audit_report(weather, result["calendar"],
                           result["menu"], result["master"],
                           result["high_freq"])

    print("\n" + "=" * 60)
    print("Phase 2 执行完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()
