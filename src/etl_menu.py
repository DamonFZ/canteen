# =============================================================================
# etl_menu.py —— 菜单 Excel 多 Sheet 解析、归一化与标签提取
# =============================================================================
# 严格只读 A/B/C 三列（min_col=1, max_col=3），跳过前 2 行表头，
# 绝不触碰右侧残留噪音列。
# =============================================================================
import re
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml
import pandas as pd
from openpyxl import load_workbook


# ---------------------------------------------------------------------------
# 路径工具（项目根定位）
# ---------------------------------------------------------------------------
def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def load_configs():
    """加载 project.yaml, dish_dictionary.yaml, special_events.yaml"""
    root = _project_root()
    with open(root / "config" / "project.yaml", "r", encoding="utf-8") as f:
        project = yaml.safe_load(f)
    with open(root / "config" / "dish_dictionary.yaml", "r", encoding="utf-8") as f:
        dish_dict = yaml.safe_load(f)
    with open(root / "config" / "special_events.yaml", "r", encoding="utf-8") as f:
        events = yaml.safe_load(f)
    return project, dish_dict, events


# ---------------------------------------------------------------------------
# 文本清洗：空格/逗号剥离 + 括号归一 + 子串替换
# ---------------------------------------------------------------------------
def clean_dish_text(raw: str, norm_cfg: Dict, is_soup_slot: bool = False) -> Tuple[str, List[str]]:
    """
    返回 (归一化后的菜名, 触发的替换日志列表)
    """
    if raw is None:
        return "", []

    text = str(raw).strip()
    triggered: List[str] = []

    # Step 1: 去除所有空格、中文/英文逗号
    text = text.replace(" ", "").replace("，", "").replace(",", "").replace("　", "")

    # Step 2: 统一括号内 "不辣" 变体
    for pat in norm_cfg.get("bracket_normalize", {}).get("patterns", []):
        if pat[0] in text:
            text = text.replace(pat[0], pat[1])
            triggered.append(f"bracket:{pat[0]}->{pat[1]}")

    # Step 3: 子串替换（长在前，短在后）
    for src, dst in norm_cfg.get("substitutions", []):
        if src in text:
            text = text.replace(src, dst)
            triggered.append(f"sub:{src}->{dst}")

    # Step 4: 汤品后缀归一（仅 soup 槽位）
    if is_soup_slot:
        for src, dst in norm_cfg.get("soup_suffix_rules", []):
            if src in text and text.endswith(src):
                text = text[: -len(src)] + dst
                triggered.append(f"soup_suffix:{src}->{dst}")

    return text, triggered


# ---------------------------------------------------------------------------
# 分类器：蛋白质来源 / 烹调方式 / 汤品类型 / 硬菜识别
# ---------------------------------------------------------------------------
def classify_protein(norm_dish: str, protein_rules: List[Dict]) -> str:
    for rule in protein_rules:
        # 空关键词规则视为兜底：直接返回
        if not rule["keywords"]:
            return rule["label"]
        for kw in rule["keywords"]:
            if kw and kw in norm_dish:
                return rule["label"]
    return "未分类"


def classify_cooking(norm_dish: str, cooking_rules: List[Dict]) -> str:
    for rule in cooking_rules:
        # 先检查组合关键词（如 "紫苏排骨"）
        for kw in rule["keywords"]:
            if kw and kw in norm_dish:
                return rule["label"]
    return "其他家常"


def classify_soup(norm_dish: str, soup_rules: List[Dict]) -> str:
    for rule in soup_rules:
        for kw in rule["keywords"]:
            if kw and kw in norm_dish:
                return rule["label"]
    return "其他汤"


def is_hero(norm_dish: str, hero_keywords: List[str]) -> bool:
    return any(kw in norm_dish for kw in hero_keywords)


# ---------------------------------------------------------------------------
# 槽位判定（7 道 vs 5 道菜）
# ---------------------------------------------------------------------------
def assign_slots(dishes: List[str]) -> List[str]:
    """
    dishes: 按顺序排列的菜品列表（长度 = 5 或 7）
    返回同长度的 slot 列表
    """
    n = len(dishes)
    slots = []
    if n == 7:
        slots = ["meat", "meat", "meat", "veg", "veg", "veg", "soup"]
    elif n == 5:
        slots = ["meat", "meat", "veg", "veg", "soup"]
    else:
        # 其他长度：最后一道是 soup，前面全兜底 meat
        slots = ["meat"] * (n - 1) + ["soup"]
    return slots


# ---------------------------------------------------------------------------
# 主入口：菜单 ETL
# ---------------------------------------------------------------------------
def run_etl_menu() -> pd.DataFrame:
    """
    解析菜单 Excel，输出 menu_long.csv 和 menu_daily_meal.csv。
    返回 menu_long DataFrame 供下游对齐使用。
    """
    project, dish_dict, events = load_configs()

    raw_path = _project_root() / project["raw_menu_path"]
    proc_dir = _project_root() / project["processed_dir"]
    proc_dir.mkdir(parents=True, exist_ok=True)

    date_start = pd.Timestamp(project["date_range"]["start"])
    date_end = pd.Timestamp(project["date_range"]["end"])

    ws_re = re.compile(r"(\d{1,2})\.(\d{1,2})")

    # 特殊事件标记
    copy_suspect = list(events.get("menu_copy_suspect_dates", {}).keys())

    wb = load_workbook(str(raw_path), data_only=True)

    # menu_long 累积：(date, meal, dish_pos, raw_dish, norm_dish, slot, ...)
    long_rows: List[Dict] = []
    # menu_daily_meal 累积
    daily_rows: List[Dict] = []

    total_dates = set()

    for sheet_name in wb.sheetnames:
        ws = wb[sheet_name]
        # 只读 A/B/C 三列
        rows_iter = ws.iter_rows(min_row=1, max_row=ws.max_row,
                                 min_col=1, max_col=3, values_only=True)

        # 跳过前 2 行（标题 + 表头）
        rows = list(rows_iter)
        data_rows = rows[2:]

        i = 0
        while i < len(data_rows):
            row = data_rows[i]
            a_val, b_val, c_val = row[0], row[1], row[2]

            # 识别日期行
            if a_val is not None:
                a_str = str(a_val)
                m = ws_re.search(a_str)
                if m:
                    month, day = int(m.group(1)), int(m.group(2))
                    try:
                        dt = pd.Timestamp(year=2026, month=month, day=day)
                    except ValueError:
                        i += 1
                        continue

                    # 日期范围过滤
                    if dt < date_start or dt > date_end:
                        # 跳到下一个日期行
                        i += 1
                        continue

                    total_dates.add(dt.date().isoformat())

                    # 收集该日期下所有菜品（午餐 B 列、晚餐 C 列）
                    lunch_raw: List[str] = []
                    dinner_raw: List[str] = []

                    # 当前行本身可能也有菜品（虽然通常日期行只有 A 列有值）
                    # 往下扫直到遇到下一个日期行或空行块
                    scan_i = i
                    while scan_i < len(data_rows):
                        sr = data_rows[scan_i]
                        sa, sb, sc = sr[0], sr[1], sr[2]

                        # 遇到下一个日期行停止
                        if scan_i > i and sa is not None and ws_re.search(str(sa)):
                            break

                        if sb is not None and str(sb).strip() != "":
                            lunch_raw.append(str(sb).strip())
                        if sc is not None and str(sc).strip() != "":
                            dinner_raw.append(str(sc).strip())

                        # 如果 B、C 都为空且不是日期行，也继续扫（可能是空行分隔）
                        scan_i += 1

                    i = scan_i  # 跳到下一个日期

                    # 分别处理午餐 / 晚餐
                    for meal_name, raw_list in [("lunch", lunch_raw), ("dinner", dinner_raw)]:
                        if not raw_list:
                            # 全空（休店日），只在 daily_meal 里占位
                            continue

                        slot_list = assign_slots(raw_list)
                        dishes_joined = "|".join(raw_list)
                        norm_dishes = []
                        hero_count = 0
                        soup_norm = ""
                        soup_type = ""

                        for pos, (raw_d, slot) in enumerate(zip(raw_list, slot_list), start=1):
                            is_soup = (slot == "soup")
                            norm_d, triggered = clean_dish_text(
                                raw_d, dish_dict["text_normalization"], is_soup_slot=is_soup
                            )
                            norm_dishes.append(norm_d)

                            # 标签
                            hero_flag = is_hero(norm_d, dish_dict.get("hero_keywords", []))
                            if hero_flag:
                                hero_count += 1

                            if slot == "soup":
                                protein_type = classify_protein(norm_d, dish_dict["protein_rules"])
                                cooking_method = ""
                                soup_type = classify_soup(norm_d, dish_dict["soup_type_rules"])
                                soup_norm = norm_d
                            elif slot == "meat":
                                protein_type = classify_protein(norm_d, dish_dict["protein_rules"])
                                cooking_method = classify_cooking(norm_d, dish_dict["cooking_method_rules"])
                                soup_type = ""
                            else:  # veg
                                protein_type = "素食/豆制品"
                                cooking_method = ""
                                soup_type = ""

                            long_rows.append({
                                "date": dt.date().isoformat(),
                                "meal": meal_name,
                                "dish_pos": pos,
                                "raw_dish": raw_d,
                                "norm_dish": norm_d,
                                "slot": slot,
                                "is_hero": hero_flag,
                                "protein_type": protein_type,
                                "cooking_method": cooking_method,
                                "soup_type": soup_type,
                                "source_sheet": sheet_name,
                            })

                        norm_joined = "|".join(norm_dishes)

                        daily_rows.append({
                            "date": dt.date().isoformat(),
                            "meal": meal_name,
                            "dish_count": len(raw_list),
                            "dishes_joined": dishes_joined,
                            "norm_dishes_joined": norm_joined,
                            "hero_count": hero_count,
                            "soup_norm": soup_norm,
                            "soup_type": soup_type,
                            "menu_copy_suspect": dt.date().isoformat() in copy_suspect,
                            "source_sheet": sheet_name,
                        })
                else:
                    i += 1
            else:
                i += 1

    # 构建 DataFrame
    df_long = pd.DataFrame(long_rows)
    df_daily = pd.DataFrame(daily_rows)

    # 排序
    if not df_long.empty:
        df_long = df_long.sort_values(["date", "meal", "dish_pos"]).reset_index(drop=True)
    if not df_daily.empty:
        df_daily = df_daily.sort_values(["date", "meal"]).reset_index(drop=True)

    # 写 CSV
    df_long.to_csv(proc_dir / "menu_long.csv", index=False, encoding="utf-8-sig")
    df_daily.to_csv(proc_dir / "menu_daily_meal.csv", index=False, encoding="utf-8-sig")

    print(f"[etl_menu] menu_long.csv: {len(df_long)} 行, "
          f"日期覆盖 {df_long['date'].nunique()} 天, 唯一 norm_dish={df_long['norm_dish'].nunique()}")
    print(f"[etl_menu] menu_daily_meal.csv: {len(df_daily)} 行")

    return df_long


if __name__ == "__main__":
    run_etl_menu()
