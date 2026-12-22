# =============================================================================
# build_features.py —— 日历/农历 + 菜单结构 + 主宽表合表
# =============================================================================
# 输出：
#   calendar_features.csv  (153 行, date 粒度)
#   menu_features.csv       (date × meal 粒度)
#   high_freq_dishes.csv    (高频荤菜 0/1 矩阵)
#   master_meal.csv         (最终建模主宽表)
# =============================================================================
import sys
from pathlib import Path

import yaml
import numpy as np
import pandas as pd
from lunardate import LunarDate


def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def load_cfgs():
    root = _project_root()
    with open(root / "config" / "project.yaml", "r", encoding="utf-8") as f:
        project = yaml.safe_load(f)
    with open(root / "config" / "calendar_2026.yaml", "r", encoding="utf-8") as f:
        cal = yaml.safe_load(f)
    return project, cal


def build_calendar_features() -> pd.DataFrame:
    """
    生成 calendar_features.csv（2026-07-01 至 2026-11-30，共 153 行）
    """
    project, cal = load_cfgs()
    proc_dir = _project_root() / "data" / "processed"

    start = pd.Timestamp(project["date_range"]["start"])
    end = pd.Timestamp(project["date_range"]["end"])
    dates = pd.date_range(start, end)

    stat_hol = set(cal.get("statutory_holidays", []))
    makeup = set(cal.get("makeup_workdays", []))
    pre_hol = set(cal.get("pre_holiday_days", []))
    post_hol = set(cal.get("post_holiday_days", []))
    sv_start = cal.get("summer_vacation", {}).get("start")
    sv_end = cal.get("summer_vacation", {}).get("end")

    dow_cn = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"]

    rows = []
    for i, d in enumerate(dates):
        ds = d.strftime("%Y-%m-%d")
        dow = d.weekday()
        month = d.month
        dom = d.day

        # 农历
        try:
            ld = LunarDate.from_solar_date(d.year, d.month, d.day)
            lm, lday = ld.month, ld.day
        except Exception:
            lm, lday = None, None

        is_weekend = dow >= 5
        is_stat = ds in stat_hol
        is_makeup = ds in makeup
        is_workday = (dow < 5 and not is_stat) or is_makeup

        is_pre = ds in pre_hol
        is_post = ds in post_hol
        is_sv = (sv_start and sv_end and sv_start <= ds <= sv_end)

        # 农历标志
        is_lunar_1or15 = lday in (1, 15) if lday else False
        is_zhongyuan = (lm == 7 and lday == 15) if (lm and lday) else False

        # 上中下旬
        if dom <= 10:
            period = "上旬"
        elif dom <= 20:
            period = "中旬"
        else:
            period = "下旬"

        rows.append({
            "date": ds,
            "day_index": i,
            "month": month,
            "day_of_month": dom,
            "dow": dow,
            "dow_cn": dow_cn[dow],
            "is_weekend_cal": is_weekend,
            "is_statutory_holiday": is_stat,
            "is_makeup_workday": is_makeup,
            "is_workday": is_workday,
            "is_pre_holiday": is_pre,
            "is_post_holiday": is_post,
            "is_summer_vacation": is_sv,
            "lunar_month": lm,
            "lunar_day": lday,
            "is_lunar_1_or_15": is_lunar_1or15,
            "is_zhongyuan": is_zhongyuan,
            "month_period": period,
        })

    df = pd.DataFrame(rows)
    df.to_csv(proc_dir / "calendar_features.csv", index=False, encoding="utf-8-sig")
    print(f"[calendar] calendar_features.csv: {len(df)} 行, {df['date'].nunique()} 天")
    return df


def build_menu_features() -> pd.DataFrame:
    """
    生成 menu_features.csv（date × meal 粒度）
    从 menu_long.csv + menu_daily_meal.csv 计算核心强度、品类和跨日特征
    """
    root = _project_root()
    proc_dir = root / "data" / "processed"

    menu_long = pd.read_csv(proc_dir / "menu_long.csv")
    menu_daily = pd.read_csv(proc_dir / "menu_daily_meal.csv")

    # ---- 1. 核心强度特征 (从 menu_daily) ----
    mf = menu_daily[["date", "meal", "dish_count", "hero_count", "soup_norm",
                     "soup_type", "menu_copy_suspect"]].copy()
    mf["is_zero_hero"] = mf["hero_count"] == 0
    mf["is_multi_hero"] = mf["hero_count"] >= 2

    # ---- 2. 品类与做法 0/1 标记（仅看 slot == meat）----
    meat = menu_long[menu_long["slot"] == "meat"].copy()
    soup = menu_long[menu_long["slot"] == "soup"].copy()

    meat_group = meat.groupby(["date", "meal"])
    soup_group = soup.groupby(["date", "meal"])

    # 构建 (date, meal) -> 标签聚合
    def _any_true(df_slice, col, val=None):
        if val is not None:
            return (df_slice[col] == val).any()
        return df_slice[col].astype(bool).any()

    # 烹调方式 & 蛋白类型
    meat_methods = meat.pivot_table(index=["date", "meal"], columns="cooking_method",
                                     aggfunc="size", fill_value=0).reset_index()
    meat_proteins = meat.pivot_table(index=["date", "meal"], columns="protein_type",
                                      aggfunc="size", fill_value=0).reset_index()
    soup_types = soup.pivot_table(index=["date", "meal"], columns="soup_type",
                                   aggfunc="size", fill_value=0).reset_index()

    # 合并到 mf
    mf = mf.merge(meat_methods, on=["date", "meal"], how="left")
    mf = mf.merge(meat_proteins, on=["date", "meal"], how="left")
    mf = mf.merge(soup_types, on=["date", "meal"], how="left")

    # 0/1 标记
    meat_method_cols = ["烧卤白切扒类", "酿菜", "酸甜炸酥", "蒸制", "焖红烧焗", "小炒滑蛋"]
    for c in meat_method_cols:
        if c in mf.columns:
            mf[c] = mf[c].fillna(0).astype(int) > 0
        else:
            mf[c] = False

    meat_protein_cols = ["牛肉", "海鲜贝类", "鱼饼", "鲜鱼", "鸡肉", "鸭肉",
                         "猪肉_大荤", "肉饼酿菜", "腊味火腿", "猪肉_家常", "蛋类"]
    for c in meat_protein_cols:
        if c in mf.columns:
            mf[c] = mf[c].fillna(0).astype(int) > 0
        else:
            mf[c] = False

    soup_type_cols = ["老火煲汤", "羹类", "凉茶糖水", "滚汤蛋花汤"]
    for c in soup_type_cols:
        if c in mf.columns:
            mf[c] = mf[c].fillna(0).astype(int) > 0
        else:
            mf[c] = False

    # 重命名为用户指定列名
    mf = mf.rename(columns={
        "烧卤白切扒类": "has_roast_braised",
        "鲜鱼": "has_fresh_fish",
        "猪肉_大荤": "has_big_pork",
        "酿菜": "has_stuffed_dish",
        "腊味火腿": "has_cured_meat",
    })

    # 组合稀有蛋白标记
    mf["has_rare_protein"] = mf["牛肉"] | mf["海鲜贝类"]

    # 鸡肉/鸭肉蒸焖类（非烧卤）
    mf["has_poultry_stew_steam"] = (
        (mf["鸡肉"] | mf["鸭肉"])
        & (~mf["has_roast_braised"])
    )

    # 汤品特征
    mf["is_laohuo_soup"] = mf["老火煲汤"]
    # is_chicken_laohuo: 老火煲汤 且 soup_norm 含 "鸡"
    soup_norm_map = soup.pivot_table(index=["date", "meal"], values="norm_dish",
                                      aggfunc=lambda x: x.iloc[0]).reset_index()
    soup_norm_map.columns = ["date", "meal", "_soup_norm_text"]
    mf = mf.merge(soup_norm_map, on=["date", "meal"], how="left")
    mf["is_chicken_laohuo"] = mf["is_laohuo_soup"] & mf["_soup_norm_text"].fillna("").str.contains("鸡")
    mf = mf.drop(columns=["_soup_norm_text"])

    # ---- 3. 跨日动态特征 ----
    mf = mf.sort_values(["meal", "date"]).reset_index(drop=True)

    # prev_day_hero_diff / next_day_hero_diff
    mf["prev_day_hero_diff"] = mf.groupby("meal")["hero_count"].diff()
    mf["prev_day_hero_diff"] = mf["prev_day_hero_diff"].fillna(0)

    mf["next_day_hero_diff"] = mf.groupby("meal")["hero_count"].diff(periods=-1)
    mf["next_day_hero_diff"] = mf["next_day_hero_diff"].fillna(0)

    # has_next_day_menu: next row 存在（不同 meal 没关系，只看是否有下一个同餐段记录）
    mf["has_next_day_menu"] = mf.groupby("meal")["date"].shift(-1).notna()

    # repeat_3d_meat_ratio: 本餐 meat 槽位 norm_dish 中，在过去 3 个自然日内同餐段出现过的比例
    # 逻辑：取当前 (date, meal) 的 meat 菜集合，查过去 3 天内同 meal 的所有 meat 菜，
    #       计算交集占本餐总数的比例
    def _calc_repeat_3d(group):
        """在已按 (meal, date) 排序的 group 上逐行计算"""
        dates = group["date"].values
        dishes_list = group["_meat_norm_set"].values  # 每行是一个 frozenset
        ratios = []
        for i in range(len(group)):
            current_date = dates[i]
            current_set = dishes_list[i]
            if len(current_set) == 0:
                ratios.append(0.0)
                continue
            # 过去 3 个自然日（不含今天）
            past_dates = pd.date_range(end=pd.Timestamp(current_date) - pd.Timedelta(days=1),
                                       periods=3, freq="D").strftime("%Y-%m-%d")
            past_idx = [j for j in range(len(group)) if dates[j] in past_dates]
            past_union = set()
            for j in past_idx:
                past_union.update(dishes_list[j])
            overlap = current_set & past_union
            ratio = len(overlap) / len(current_set)
            ratios.append(ratio)
        return ratios

    # 构建 (date, meal) -> meat 菜品 set
    meat_set_map = meat.groupby(["date", "meal"])["norm_dish"].apply(
        lambda x: frozenset(x.tolist())
    ).reset_index()
    meat_set_map.columns = ["date", "meal", "_meat_norm_set"]
    # 对没有 meat 槽位的 (date, meal) 填空集
    mf = mf.merge(meat_set_map, on=["date", "meal"], how="left")
    mf["_meat_norm_set"] = mf["_meat_norm_set"].apply(
        lambda x: frozenset() if pd.isna(x) else x
    )

    ratios = []
    for meal_name, grp in mf.groupby("meal"):
        ratios.extend(_calc_repeat_3d(grp.sort_values("date")))
    mf = mf.sort_values(["meal", "date"]).reset_index(drop=True)
    mf["repeat_3d_meat_ratio"] = ratios
    mf["repeat_3d_meat_ratio"] = mf["repeat_3d_meat_ratio"].clip(0.0, 1.0)
    mf = mf.drop(columns=["_meat_norm_set"])

    # 排序输出
    mf = mf.sort_values(["date", "meal"]).reset_index(drop=True)

    # 保留有用列（去掉中间 pivot 产生的额外列）
    keep_cols = ["date", "meal", "dish_count", "hero_count", "is_zero_hero", "is_multi_hero",
                 "has_roast_braised", "has_fresh_fish", "has_big_pork",
                 "has_stuffed_dish", "has_cured_meat", "has_rare_protein",
                 "has_poultry_stew_steam", "is_laohuo_soup", "is_chicken_laohuo",
                 "repeat_3d_meat_ratio", "prev_day_hero_diff", "next_day_hero_diff",
                 "has_next_day_menu", "menu_copy_suspect"]
    mf = mf[keep_cols].copy()

    # 确保类型
    bool_cols = [c for c in mf.columns if c.startswith("has_") or c.startswith("is_")]
    for c in bool_cols:
        if mf[c].dtype != bool:
            mf[c] = mf[c].astype(bool)
    mf["prev_day_hero_diff"] = mf["prev_day_hero_diff"].astype(float)
    mf["next_day_hero_diff"] = mf["next_day_hero_diff"].astype(float)

    mf.to_csv(proc_dir / "menu_features.csv", index=False, encoding="utf-8-sig")
    print(f"\n[menu_features] menu_features.csv: {len(mf)} 行 ({mf['date'].nunique()} 天 × 2 餐)")
    print(f"  hero 分布: zero={mf['is_zero_hero'].sum()}, multi={mf['is_multi_hero'].sum()}")
    print(f"  repeat_3d_meat_ratio: mean={mf['repeat_3d_meat_ratio'].mean():.3f}, min={mf['repeat_3d_meat_ratio'].min():.3f}, max={mf['repeat_3d_meat_ratio'].max():.3f}")

    return mf


def build_high_freq_dishes() -> tuple[pd.DataFrame, list[str]]:
    """
    从 valid_full_channel 窗口内筛选出现 >= 10 次的高频荤菜（meat 槽位）
    返回 (0/1 特征矩阵, 菜名列表)
    """
    root = _project_root()
    proc_dir = root / "data" / "processed"

    menu_long = pd.read_csv(proc_dir / "menu_long.csv")
    revenue_daily = pd.read_csv(proc_dir / "revenue_daily.csv")

    # valid_full_channel 有效日期
    valid_dates = set(revenue_daily[revenue_daily["valid_full_channel"]]["date"])

    # 筛选主窗口内的 meat 槽位
    meat_in_window = menu_long[
        (menu_long["slot"] == "meat") & (menu_long["date"].isin(valid_dates))
    ]

    dish_counts = meat_in_window.groupby("norm_dish").size().reset_index(name="count")
    high_freq = dish_counts[dish_counts["count"] >= 10].sort_values("count", ascending=False)
    print(f"\n[high_freq] 主窗口内 meat 槽位总菜名: {len(dish_counts)}, 出现 >=10 次: {len(high_freq)}")

    # 生成 0/1 矩阵: (date, meal) × dish_<菜名>
    freq_dishes = high_freq["norm_dish"].tolist()
    all_meals = menu_long[["date", "meal"]].drop_duplicates().sort_values(["date", "meal"])

    matrix = all_meals.copy()
    for dname in freq_dishes:
        col = f"dish_{dname}"
        # 该 (date, meal) 是否含此菜
        presence = menu_long[
            (menu_long["slot"] == "meat") & (menu_long["norm_dish"] == dname)
        ][["date", "meal"]].drop_duplicates()
        matrix[col] = 0
        matrix = matrix.merge(presence.assign(**{col: 1}), on=["date", "meal"],
                              how="left", suffixes=("", "_y"))
        matrix[col] = matrix[col].fillna(0).astype(int)
        # 清理可能残留的 _y 列
        dup_col = f"{col}_y"
        if dup_col in matrix.columns:
            matrix[col] = matrix[col].fillna(0).astype(int)
            matrix = matrix.drop(columns=[dup_col])

    # 只保留在主窗口内的行（高频菜矩阵也只针对主窗口，供 Phase 4 Bootstrap 使用）
    matrix = matrix[matrix["date"].isin(valid_dates)].copy()

    matrix.to_csv(proc_dir / "high_freq_dishes.csv", index=False, encoding="utf-8-sig")
    print(f"  -> high_freq_dishes.csv: {len(matrix)} 行 × {len(freq_dishes)} 高频菜列")

    return matrix, freq_dishes


def build_master_meal() -> pd.DataFrame:
    """
    主宽表合表：
      以 base_aligned_meal.csv 为左表，
      按 (date, meal) 关联 weather_window.csv + menu_features.csv + high_freq_dishes.csv，
      按 date 关联 calendar_features.csv
    """
    root = _project_root()
    proc_dir = root / "data" / "processed"

    base = pd.read_csv(proc_dir / "base_aligned_meal.csv")
    weather = pd.read_csv(proc_dir / "weather_window.csv")
    menu_feat = pd.read_csv(proc_dir / "menu_features.csv")
    calendar = pd.read_csv(proc_dir / "calendar_features.csv")
    # high_freq 可能不存在（build_high_freq_dishes 也在本函数前调用）
    hf_path = proc_dir / "high_freq_dishes.csv"

    df = base.copy()

    # 1. 重命名渠道列（更简洁）
    rename_map = {
        "l_cash": "lunch_cash", "l_wx": "lunch_wx", "l_ali": "lunch_ali",
        "l_mkb": "lunch_mkb", "l_waimai": "lunch_waimai",
        "lunch_instore": "lunch_instore", "lunch_total": "lunch_total",
        "d_cash": "dinner_cash", "d_wx": "dinner_wx", "d_ali": "dinner_ali",
        "d_mkb": "dinner_mkb", "d_waimai": "dinner_waimai",
        "dinner_instore": "dinner_instore", "dinner_total": "dinner_total",
        "meal_total": "meal_total", "recharge": "recharge", "stated_o": "stated_o",
    }
    df = df.rename(columns=rename_map)

    # 2. 关联 weather (date, meal)
    df = df.merge(weather, on=["date", "meal"], how="left")

    # 3. 关联 menu_features (date, meal)
    df = df.merge(menu_feat, on=["date", "meal"], how="left")

    # 4. 关联 calendar_features (date)
    cal_cols_to_keep = ["date", "month", "day_of_month", "dow", "dow_cn",
                        "is_weekend_cal", "is_statutory_holiday", "is_makeup_workday",
                        "is_workday", "is_pre_holiday", "is_post_holiday",
                        "is_summer_vacation", "lunar_month", "lunar_day",
                        "is_lunar_1_or_15", "is_zhongyuan", "month_period"]
    calendar_subset = calendar[cal_cols_to_keep].copy()
    df = df.merge(calendar_subset, on="date", how="left")

    # 5. 关联高频菜矩阵（主窗口内行）
    if hf_path.exists():
        hf = pd.read_csv(hf_path)
        # 高频菜只对 valid_full_channel 行关联，其他行填 0
        hf_cols = [c for c in hf.columns if c.startswith("dish_")]
        df = df.merge(hf, on=["date", "meal"], how="left")
        for c in hf_cols:
            df[c] = df[c].fillna(0).astype(int)

    # 6. 基础质量检查
    print(f"\n[master_meal] 宽表构建完成: {len(df)} 行 × {len(df.columns)} 列")
    na_counts = df.isna().sum()
    non_zero_na = na_counts[na_counts > 0]
    if len(non_zero_na) > 0:
        print(f"  ⚠️ 存在缺失值列: {len(non_zero_na)} 个")
        for col, cnt in non_zero_na.items():
            print(f"     {col}: {cnt}")
    else:
        print(f"  ✅ 零缺失值")

    # 排序并输出
    df = df.sort_values(["date", "meal"]).reset_index(drop=True)
    df.to_csv(proc_dir / "master_meal.csv", index=False, encoding="utf-8-sig")
    return df


def run_build_features() -> dict:
    """一键生成所有特征 CSV + master_meal.csv"""
    print("=" * 60)
    print("[build_features] 开始构建 Phase 2 特征")
    print("=" * 60)

    print("\n>>> Step 1: 日历 & 农历")
    cal_df = build_calendar_features()

    print("\n>>> Step 2: 菜单结构 & 跨日特征")
    menu_df = build_menu_features()

    print("\n>>> Step 3: 高频荤菜矩阵")
    hf_matrix, hf_list = build_high_freq_dishes()

    print("\n>>> Step 4: 主宽表合表")
    master = build_master_meal()

    return {
        "calendar": cal_df,
        "menu": menu_df,
        "high_freq": hf_list,
        "master": master,
    }


if __name__ == "__main__":
    run_build_features()
