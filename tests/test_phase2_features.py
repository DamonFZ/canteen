# =============================================================================
# tests/test_phase2_features.py —— Phase 2 特征与宽表完整性断言
# =============================================================================
import sys
from pathlib import Path

import pytest
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
EXT = ROOT / "data" / "external"


@pytest.fixture(scope="session")
def weather():
    return pd.read_csv(PROC / "weather_window.csv")

@pytest.fixture(scope="session")
def calendar():
    return pd.read_csv(PROC / "calendar_features.csv")

@pytest.fixture(scope="session")
def master():
    return pd.read_csv(PROC / "master_meal.csv")

@pytest.fixture(scope="session")
def base_meal():
    return pd.read_csv(PROC / "base_aligned_meal.csv")

@pytest.fixture(scope="session")
def hf():
    return pd.read_csv(PROC / "high_freq_dishes.csv")

@pytest.fixture(scope="session")
def revenue():
    return pd.read_csv(PROC / "revenue_daily.csv")

@pytest.fixture(scope="session")
def menu_long():
    return pd.read_csv(PROC / "menu_long.csv")


# =========================================================================
# 测试组 1: 天气窗口
# =========================================================================
class TestWeatherWindow:
    def test_row_count(self, weather):
        """weather_window.csv 恰好 306 行 (153 天 × 2 餐)"""
        assert len(weather) == 306, f"weather_window 行数 = {len(weather)}"

    def test_zero_missing(self, weather):
        """所有数值与分类列零缺失值"""
        assert weather.isna().sum().sum() == 0, \
            f"weather_window 缺失值: {weather.isna().sum().sum()}"

    def test_cache_exists(self):
        """Open-Meteo 缓存文件存在"""
        cache = EXT / "open_meteo_hourly_20260629_20261130.csv"
        assert cache.exists(), f"缓存文件不存在: {cache}"


# =========================================================================
# 测试组 2: 日历 & 农历锚点
# =========================================================================
class TestCalendarFeatures:
    def test_lunar_anchor_midautumn(self, calendar):
        """2026-09-25 = 农历 8 月 15 日 (中秋)"""
        row = calendar[calendar["date"] == "2026-09-25"].iloc[0]
        assert row["lunar_month"] == 8, f"应为农历 8 月，实际 {row['lunar_month']}"
        assert row["lunar_day"] == 15, f"应为农历 15 日，实际 {row['lunar_day']}"

    def test_lunar_anchor_chongyang(self, calendar):
        """2026-10-18 = 农历 9 月 9 日 (重阳)"""
        row = calendar[calendar["date"] == "2026-10-18"].iloc[0]
        assert row["lunar_month"] == 9, f"应为农历 9 月，实际 {row['lunar_month']}"
        assert row["lunar_day"] == 9, f"应为农历 9 日，实际 {row['lunar_day']}"

    def test_makeup_workday_1010(self, calendar):
        """2026-10-10 周六 = 补班"""
        row = calendar[calendar["date"] == "2026-10-10"].iloc[0]
        assert row["is_makeup_workday"] == True
        assert row["is_workday"] == True
        assert row["is_weekend_cal"] == True  # 周六

    def test_makeup_workday_0920(self, calendar):
        """2026-09-20 周日 = 补班"""
        row = calendar[calendar["date"] == "2026-09-20"].iloc[0]
        assert row["is_makeup_workday"] == True
        assert row["is_workday"] == True
        assert row["is_weekend_cal"] == True

    def test_statutory_holiday_1005(self, calendar):
        """2026-10-05 周一 = 法定节假日"""
        row = calendar[calendar["date"] == "2026-10-05"].iloc[0]
        assert row["is_statutory_holiday"] == True
        assert row["is_workday"] == False
        assert row["is_weekend_cal"] == False  # 周一

    def test_row_count(self, calendar):
        """calendar_features.csv 153 行"""
        assert len(calendar) == 153

    def test_lunar_15_listed(self, calendar):
        """农历初一/十五日期数 = 10 (7-11月共5个月 × 每月初一十五)"""
        cnt = calendar["is_lunar_1_or_15"].sum()
        assert cnt == 10, f"农历初一/十五标记数 {cnt} (应为 10)"


# =========================================================================
# 测试组 3: 主宽表 master_meal
# =========================================================================
class TestMasterMeal:
    def test_row_count_matches_base(self, master, base_meal):
        """行数与 base_aligned_meal 严格一致（296 行 = 148 营业日 × 2 餐）"""
        assert len(master) == len(base_meal) == 296, \
            f"master={len(master)}, base={len(base_meal)} (应为 296)"

    def test_valid_full_channel_254(self, master):
        """valid_full_channel=True 为 254 行 (127 天 × 2 餐)"""
        assert master["valid_full_channel"].sum() == 254

    def test_valid_waimai_252(self, master):
        """valid_waimai=True 为 252 行"""
        assert master["valid_waimai"].sum() == 252

    def test_zero_missing(self, master):
        """所有特征列零缺失值"""
        na = master.isna().sum()
        non_zero = na[na > 0]
        assert len(non_zero) == 0, f"master_meal 缺失值列: {non_zero.to_dict()}"


# =========================================================================
# 测试组 4: 菜单特征质量
# =========================================================================
class TestMenuFeatureQuality:
    def test_repeat_3d_in_range(self, master):
        """repeat_3d_meat_ratio 严格落在 [0.0, 1.0]"""
        assert master["repeat_3d_meat_ratio"].min() >= 0.0
        assert master["repeat_3d_meat_ratio"].max() <= 1.0

    def test_no_other_cooking_method(self, menu_long):
        """cooking_method == '其他家常' 数量为 0（Phase 1 词典微调后消除）"""
        n = len(menu_long[menu_long["cooking_method"] == "其他家常"])
        assert n == 0, f"其他家常 {n} 条 (应为 0)"


# =========================================================================
# 测试组 5: 高频荤菜矩阵
# =========================================================================
class TestHighFreqDishes:
    def test_contains_expected(self, hf):
        """高频菜矩阵应包含烧鸭、白切鸡、卤水鸡腿、黑椒鸡扒"""
        dish_cols = [c for c in hf.columns if c.startswith("dish_")]
        names = [c[len("dish_"):] for c in dish_cols]
        expected = ["烧鸭", "白切鸡", "卤水鸡腿", "黑椒鸡扒"]
        for n in expected:
            assert n in names, f"高频菜缺失: {n}"

    def test_all_ge_10(self, hf, menu_long, revenue):
        """所有入选高频菜在主窗口内出现次数均 >= 10"""
        valid_dates = set(revenue[revenue["valid_full_channel"]]["date"])
        meat_window = menu_long[
            (menu_long["slot"] == "meat") & (menu_long["date"].isin(valid_dates))
        ]
        dish_cols = [c for c in hf.columns if c.startswith("dish_")]
        for col in dish_cols:
            dname = col[len("dish_"):]
            cnt = len(meat_window[meat_window["norm_dish"] == dname])
            assert cnt >= 10, f"{dname} 在主窗口内仅 {cnt} 次 (应为 >= 10)"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
