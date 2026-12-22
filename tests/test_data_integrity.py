# =============================================================================
# tests/test_data_integrity.py —— 严格数据完整性断言
# =============================================================================
# 运行方式: pytest -v tests/test_data_integrity.py
# 所有断言必须通过才能进入 Phase 2
# =============================================================================
import sys
from pathlib import Path

import pytest
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"

# 读取数据（测试入口的 fixture）
@pytest.fixture(scope="session")
def menu_long():
    return pd.read_csv(PROC / "menu_long.csv")

@pytest.fixture(scope="session")
def menu_daily():
    return pd.read_csv(PROC / "menu_daily_meal.csv")

@pytest.fixture(scope="session")
def revenue_daily():
    return pd.read_csv(PROC / "revenue_daily.csv")

@pytest.fixture(scope="session")
def base_meal():
    return pd.read_csv(PROC / "base_aligned_meal.csv")


# =========================================================================
# 测试组 1: 日期边界断言
# =========================================================================
class TestDateBoundary:
    def test_no_december_data_in_menu(self, menu_long):
        """菜单表严禁出现 2026-12 的任何数据"""
        dec = menu_long[menu_long["date"].str.startswith("2026-12")]
        assert len(dec) == 0, f"菜单表出现 {len(dec)} 条 12 月数据"

    def test_no_december_data_in_revenue(self, revenue_daily):
        """营收表严禁出现 2026-12 的任何数据"""
        dec = revenue_daily[revenue_daily["date"].str.startswith("2026-12")]
        assert len(dec) == 0, f"营收表出现 {len(dec)} 条 12 月数据"

    def test_revenue_daily_row_count(self, revenue_daily):
        """revenue_daily.csv 必须恰好 153 行 (2026-07-01 至 2026-11-30)"""
        assert len(revenue_daily) == 153, f"期望 153 行，实际 {len(revenue_daily)} 行"

    def test_date_continuity(self, revenue_daily):
        """日期必须连续（无缺失自然日）"""
        dates = pd.to_datetime(revenue_daily["date"]).sort_values()
        expected = pd.date_range("2026-07-01", "2026-11-30")
        assert list(dates) == list(expected), "日期序列不连续"


# =========================================================================
# 测试组 2: 休店日交叉断言
# =========================================================================
class TestClosedDays:
    CLOSED_DATES = {"2026-07-18", "2026-09-25", "2026-10-01", "2026-10-02", "2026-10-03"}

    def test_meal_total_zero_exactly_5_days(self, revenue_daily):
        """meal_total == 0 必须恰好 5 天"""
        zero_days = set(revenue_daily[~revenue_daily["is_open"]]["date"])
        assert zero_days == self.CLOSED_DATES, \
            f"meal_total==0 日期 {zero_days} ≠ 预期 {self.CLOSED_DATES}"

    def test_closed_days_have_no_menu(self, menu_long):
        """休店日在菜单表中必须为 0 条"""
        for d in self.CLOSED_DATES:
            n = len(menu_long[menu_long["date"] == d])
            assert n == 0, f"{d} 应为休店无菜单，实际有 {n} 条菜品"

    def test_closed_days_no_meal_rows(self, revenue_daily, base_meal):
        """休店日不应出现在 base_aligned_meal 中"""
        for d in self.CLOSED_DATES:
            assert d not in base_meal["date"].values, \
                f"{d} 是休店日，不应出现在 base_aligned_meal"
        # base_aligned_meal 也不应有 10/18 剔除日
        assert "2026-10-18" not in base_meal["date"].values, \
            "2026-10-18 是剔除日，不应出现在 base_aligned_meal"


# =========================================================================
# 测试组 3: 账目精确核对断言（误差 < 0.01）
# =========================================================================
class TestFinancialReconciliation:
    def test_total_stated_o(self, revenue_daily):
        """stated_o 合计必须 = 374687.40"""
        assert abs(revenue_daily["stated_o"].sum() - 374687.40) < 0.01, \
            f"stated_o 合计 = {revenue_daily['stated_o'].sum():.2f}"

    def test_total_recharge(self, revenue_daily):
        """recharge 合计必须 = 14052.00"""
        assert abs(revenue_daily["recharge"].sum() - 14052.00) < 0.01, \
            f"recharge 合计 = {revenue_daily['recharge'].sum():.2f}"

    def test_total_meal(self, revenue_daily):
        """meal_total 合计必须 = 360635.40"""
        assert abs(revenue_daily["meal_total"].sum() - 360635.40) < 0.01, \
            f"meal_total 合计 = {revenue_daily['meal_total'].sum():.2f}"

    def test_row_level_identity(self, revenue_daily):
        """逐行断言 abs(stated_o - (meal_total + recharge)) < 1e-6"""
        diffs = (revenue_daily["stated_o"] - (revenue_daily["meal_total"] + revenue_daily["recharge"])).abs()
        bad = revenue_daily[diffs >= 1e-6]
        assert len(bad) == 0, \
            f"{len(bad)} 行 stated_o ≠ meal_total + recharge（误差>=1e-6）"

    def test_valid_days_excluding_chongyang(self, revenue_daily):
        """剔除重阳节 10/18 后有效营业天数 = 147"""
        valid = revenue_daily[revenue_daily["is_open"] & ~revenue_daily["is_excluded"]]
        assert len(valid) == 147, f"有效营业天数 = {len(valid)}（应为 147）"

    def test_meal_excluding_chongyang(self, revenue_daily):
        """剔除重阳节后纯餐费 = 360391.40"""
        valid = revenue_daily[revenue_daily["is_open"] & ~revenue_daily["is_excluded"]]
        assert abs(valid["meal_total"].sum() - 360391.40) < 0.01, \
            f"剔除重阳节后纯餐费 = {valid['meal_total'].sum():.2f}"


# =========================================================================
# 测试组 4: 主模型窗口精确断言（valid_full_channel == True）
# =========================================================================
class TestMainModelWindow:
    def test_valid_full_channel_days(self, revenue_daily):
        """valid_full_channel=True 必须恰好 127 天"""
        n = revenue_daily["valid_full_channel"].sum()
        assert n == 127, f"valid_full_channel=True 天数 = {n}（应为 127）"

    def test_valid_full_channel_meals(self, base_meal):
        """base_aligned_meal 中 valid_full_channel=True 必须恰好 254 餐"""
        n = base_meal["valid_full_channel"].sum()
        assert n == 254, f"valid_full_channel=True 餐数 = {n}（应为 254）"

    def test_vfc_meal_total(self, revenue_daily):
        """valid_full_channel 窗口 meal_total 合计 = 318428.40"""
        vfc = revenue_daily[revenue_daily["valid_full_channel"]]
        assert abs(vfc["meal_total"].sum() - 318428.40) < 0.01

    def test_vfc_lunch_total(self, revenue_daily):
        """valid_full_channel 窗口 lunch_total 合计 = 211010.30"""
        vfc = revenue_daily[revenue_daily["valid_full_channel"]]
        assert abs(vfc["lunch_total"].sum() - 211010.30) < 0.01

    def test_vfc_lunch_instore(self, revenue_daily):
        """valid_full_channel 窗口 lunch_instore = 140223.30"""
        vfc = revenue_daily[revenue_daily["valid_full_channel"]]
        assert abs(vfc["lunch_instore"].sum() - 140223.30) < 0.01

    def test_vfc_lunch_waimai(self, revenue_daily):
        """valid_full_channel 窗口 lunch_waimai = 70787.00"""
        vfc = revenue_daily[revenue_daily["valid_full_channel"]]
        assert abs(vfc["lunch_waimai"].sum() - 70787.00) < 0.01

    def test_vfc_dinner_total(self, revenue_daily):
        """valid_full_channel 窗口 dinner_total 合计 = 107418.10"""
        vfc = revenue_daily[revenue_daily["valid_full_channel"]]
        assert abs(vfc["dinner_total"].sum() - 107418.10) < 0.01

    def test_vfc_dinner_instore(self, revenue_daily):
        """valid_full_channel 窗口 dinner_instore = 76548.10"""
        vfc = revenue_daily[revenue_daily["valid_full_channel"]]
        assert abs(vfc["dinner_instore"].sum() - 76548.10) < 0.01

    def test_vfc_dinner_waimai(self, revenue_daily):
        """valid_full_channel 窗口 dinner_waimai = 30870.00"""
        vfc = revenue_daily[revenue_daily["valid_full_channel"]]
        assert abs(vfc["dinner_waimai"].sum() - 30870.00) < 0.01

    def test_valid_waimai_days(self, revenue_daily):
        """valid_waimai=True 必须恰好 126 天 (比 valid_full_channel 少 1 天: 8/9)"""
        n = revenue_daily["valid_waimai"].sum()
        assert n == 126, f"valid_waimai=True 天数 = {n}（应为 126）"

    def test_0809_flags(self, revenue_daily):
        """8/9：valid_instore=True, valid_waimai=False"""
        row = revenue_daily[revenue_daily["date"] == "2026-08-09"]
        assert len(row) == 1
        assert row["valid_instore"].values[0] == True
        assert row["valid_waimai"].values[0] == False


# =========================================================================
# 测试组 5: 团餐控制标记断言
# =========================================================================
class TestGroupCatering:
    GROUP_DATES = {"2026-08-07", "2026-09-16", "2026-10-22", "2026-11-16"}

    def test_group_catering_count(self, base_meal):
        """is_group_catering_control=True 必须恰好 4 行"""
        gc = base_meal[base_meal["is_group_catering_control"]]
        assert len(gc) == 4, f"团餐控制行 = {len(gc)}（应为 4）"

    def test_group_catering_all_dinner(self, base_meal):
        """团餐控制行必须全部 meal == 'dinner'"""
        gc = base_meal[base_meal["is_group_catering_control"]]
        assert (gc["meal"] == "dinner").all(), "团餐控制行存在非 dinner 餐段"

    def test_group_catering_dates_exact(self, base_meal):
        """团餐控制行日期必须恰好等于 8/7, 9/16, 10/22, 11/16"""
        gc_dates = set(base_meal[base_meal["is_group_catering_control"]]["date"])
        assert gc_dates == self.GROUP_DATES, \
            f"团餐控制日期 {gc_dates} ≠ 预期 {self.GROUP_DATES}"


# =========================================================================
# 测试组 6: 菜单清洗质量断言
# =========================================================================
class TestMenuQuality:
    FORBIDDEN_WORDS = ["皖鱼", "仓鱼", "苍鱼", "咖哩", "咖啡土豆", "罗卜",
                        "五指无桃", "霸皇花", "虫草虫草花", "九菜", "凉伴",
                        "浦瓜", "黑椒鸡趴", "肉沬", "肉碎"]

    def test_menu_total_rows(self, menu_long):
        """menu_long.csv 7-11月总行数 = 2068"""
        assert len(menu_long) == 2068, f"菜单总行数 = {len(menu_long)}（应为 2068）"

    def test_menu_excluding_chongyang(self, menu_long):
        """剔除 10/18 后菜单行数 = 2058"""
        filtered = menu_long[menu_long["date"] != "2026-10-18"]
        assert len(filtered) == 2058, f"剔除 10/18 后行数 = {len(filtered)}（应为 2058）"

    def test_no_forbidden_chars_in_norm_dish(self, menu_long):
        """norm_dish 严禁残留任何指定错字"""
        for w in self.FORBIDDEN_WORDS:
            if w in menu_long["norm_dish"].values:
                matches = menu_long[menu_long["norm_dish"].str.contains(w, na=False)]
                pytest.fail(f"残留错字 '{w}'，出现在 {len(matches)} 条菜品中")

    def test_no_spaces_or_commas_in_norm_dish(self, menu_long):
        """norm_dish 严禁残留任何空格、中文逗号、英文逗号"""
        bad = menu_long[menu_long["norm_dish"].str.contains(r"[\s，,]", na=False)]
        assert len(bad) == 0, f"{len(bad)} 条 norm_dish 含空格或逗号"

    def test_no_unknown_protein_type(self, menu_long):
        """protein_type 不得出现 '未分类' 或空值"""
        bad = menu_long[menu_long["protein_type"].isin(["未分类", "", None])]
        assert len(bad) == 0, f"protein_type 未分类: {len(bad)} 条"

    def test_no_unknown_soup_type(self, menu_long):
        """soup_type 不得出现 '未分类' 或空值（仅限 soup 槽位）"""
        soup = menu_long[menu_long["slot"] == "soup"]
        bad = soup[soup["soup_type"].isin(["未分类", "", None])]
        assert len(bad) == 0, f"soup_type 未分类: {len(bad)} 条"

    def test_slot_distribution(self, menu_long):
        """每天菜数：正常日 14 (午7+晚7)，减配日 10 (午5+晚5)"""
        daily_counts = menu_long.groupby("date").size()
        dist = daily_counts.value_counts().to_dict()
        # 14道菜 = 147 天正常，10道菜 = 1 天 (10/18 重阳节)
        assert dist.get(14, 0) == 147, f"14菜天数应为 147，实际 {dist.get(14, 0)}"
        assert dist.get(10, 0) == 1, f"10菜天数应为 1，实际 {dist.get(10, 0)}"
        # 不应有其他菜数
        assert set(daily_counts.unique()).issubset({10, 14}), \
            f"发现异常菜数: {daily_counts.unique()}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
