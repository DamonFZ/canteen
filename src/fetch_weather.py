# =============================================================================
# fetch_weather.py —— Open-Meteo 历史逐小时气象拉取、缓存与餐段窗口聚合
# =============================================================================
# 数据源：Open-Meteo Archive API（免费免 Key）
# 坐标：中山竹苑 lat=22.517, lon=113.392
# 拉取范围：2026-06-29 至 2026-11-30（多拉 2 天保证 7/1 的温差计算不缺值）
# 缓存机制：本地 CSV 优先，--force-refresh 强制重拉
# =============================================================================
import argparse
import sys
from pathlib import Path

import requests
import pandas as pd
import yaml


def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _load_project_cfg() -> dict:
    root = _project_root()
    with open(root / "config" / "project.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


HOURLY_VARS = [
    "temperature_2m", "apparent_temperature", "relative_humidity_2m",
    "precipitation", "rain", "wind_speed_10m", "weather_code",
]


def fetch_raw_hourly(cfg: dict) -> pd.DataFrame:
    """调用 Open-Meteo API 拉取逐小时数据"""
    loc = cfg["location"]
    params = {
        "latitude": loc["lat"],
        "longitude": loc["lon"],
        "start_date": "2026-06-29",
        "end_date": "2026-11-30",
        "hourly": ",".join(HOURLY_VARS),
        "timezone": loc["timezone"],
    }
    url = "https://archive-api.open-meteo.com/v1/archive"
    print(f"[weather] 正在请求 Open-Meteo: {url}")
    resp = requests.get(url, params=params, timeout=60)
    resp.raise_for_status()
    data = resp.json()

    hourly = data["hourly"]
    df = pd.DataFrame(hourly)
    df["time"] = pd.to_datetime(df["time"])
    print(f"[weather] 返回 {len(df)} 个整点小时")
    return df


def get_hourly_df(cfg: dict, force_refresh: bool = False) -> pd.DataFrame:
    """获取逐小时数据（优先缓存）"""
    root = _project_root()
    ext_dir = root / "data" / "external"
    ext_dir.mkdir(parents=True, exist_ok=True)

    cache_path = ext_dir / "open_meteo_hourly_20260629_20261130.csv"

    if force_refresh or not cache_path.exists():
        df = fetch_raw_hourly(cfg)
        df.to_csv(cache_path, index=False, encoding="utf-8-sig")
        print(f"[weather] 已缓存: {cache_path}")
    else:
        print(f"[weather] 使用本地缓存: {cache_path}")
        df = pd.read_csv(cache_path)
        df["time"] = pd.to_datetime(df["time"])

    return df


def _rain_level(mm: float) -> str:
    if mm < 0.5:
        return "无雨"
    elif mm < 3.0:
        return "小雨"
    else:
        return "中大雨"


def aggregate_windows(hourly: pd.DataFrame) -> pd.DataFrame:
    """
    按餐段窗口聚合气象特征。
    返回 weather_window.csv（153 天 × 2 餐 = 306 行，2026-07-01 至 2026-11-30）
    """
    df = hourly.copy()
    df["date"] = df["time"].dt.date
    df["hour"] = df["time"].dt.hour

    # 每天的全天辅助特征
    daily = df.groupby("date").agg(
        daily_temp_max=("temperature_2m", "max"),
        daily_temp_min=("temperature_2m", "min"),
        daily_rain_sum=("precipitation", "sum"),
    ).reset_index()

    # 定义餐段窗口
    windows = {
        "lunch": [9, 10, 11, 12],
        "dinner": [15, 16, 17, 18],
    }

    rows = []
    target_dates = set(pd.date_range("2026-07-01", "2026-11-30").date)

    for meal_name, hours in windows.items():
        wdf = df[df["hour"].isin(hours)].copy()

        # 按 (date, meal) 聚合
        agg = wdf.groupby("date").agg(
            rain_window_mm=("precipitation", "sum"),
            rain_max_1h_mm=("precipitation", "max"),
            temp_window_mean=("temperature_2m", "mean"),
            apparent_temp_window_mean=("apparent_temperature", "mean"),
            humidity_window_mean=("relative_humidity_2m", "mean"),
            wind_window_max=("wind_speed_10m", "max"),
        ).reset_index()
        agg["meal"] = meal_name

        # 合并全天特征
        agg = agg.merge(daily, on="date", how="left")

        # 只保留目标日期
        agg = agg[agg["date"].isin(target_dates)].copy()

        # 派生字段
        agg["rain_window_mm"] = agg["rain_window_mm"].fillna(0)
        agg["is_rain_window"] = agg["rain_window_mm"] >= 0.5
        agg["rain_level"] = agg["rain_window_mm"].apply(_rain_level)
        agg["is_heatwave"] = (agg["daily_temp_max"] >= 35.0) | (agg["apparent_temp_window_mean"] >= 36.0)

        rows.append(agg)

    result = pd.concat(rows, ignore_index=True)
    result = result.sort_values(["date", "meal"]).reset_index(drop=True)

    # temp_diff_1d：当日窗口均值 - 前一天同餐段窗口均值
    result["date_dt"] = pd.to_datetime(result["date"])
    result = result.sort_values(["meal", "date_dt"])
    result["temp_diff_1d"] = result.groupby("meal")["temp_window_mean"].diff()
    # 第一天 NaN 填 0
    result["temp_diff_1d"] = result["temp_diff_1d"].fillna(0)
    result["is_cold_drop"] = result["temp_diff_1d"] <= -3.0

    # 日期格式化为 string
    result["date"] = result["date"].apply(lambda d: pd.Timestamp(d).strftime("%Y-%m-%d"))
    result = result.drop(columns=["date_dt"])

    # 确保类型正确
    num_cols = ["rain_window_mm", "rain_max_1h_mm", "temp_window_mean",
                "apparent_temp_window_mean", "humidity_window_mean",
                "wind_window_max", "daily_temp_max", "daily_temp_min",
                "daily_rain_sum", "temp_diff_1d"]
    for c in num_cols:
        result[c] = result[c].astype(float)
    bool_cols = ["is_rain_window", "is_heatwave", "is_cold_drop"]
    for c in bool_cols:
        result[c] = result[c].astype(bool)

    # 输出
    root = _project_root()
    proc_dir = root / "data" / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)
    out_path = proc_dir / "weather_window.csv"
    result.to_csv(out_path, index=False, encoding="utf-8-sig")

    print(f"\n[weather] weather_window.csv: {len(result)} 行")
    print(f"  日期覆盖 {result['date'].nunique()} 天 × 2 餐")
    print(f"  缺失值: {result.isna().sum().sum()} (应为 0)")
    print(f"  雨量分级: {result['rain_level'].value_counts().to_dict()}")
    print(f"  酷暑: {result['is_heatwave'].sum()} 餐, 冷空气骤降: {result['is_cold_drop'].sum()} 餐")

    return result


def run_weather(force_refresh: bool = False) -> pd.DataFrame:
    cfg = _load_project_cfg()
    hourly = get_hourly_df(cfg, force_refresh=force_refresh)
    result = aggregate_windows(hourly)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Open-Meteo 天气拉取")
    parser.add_argument("--force-refresh", action="store_true", help="强制重新请求网络")
    args = parser.parse_args()
    run_weather(force_refresh=args.force_refresh)
