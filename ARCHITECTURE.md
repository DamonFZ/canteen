# 竹苑社区饭堂营收与菜单归因分析 —— 架构说明

## 一、项目范围

**目标：** 建立可复现、可审计的饭堂营收预测数据底座，用于 Phase 2 天气 API 接入与归因建模。

**数据窗口：** 2026-07-01 → 2026-11-30（彻底剔除 12 月）

**业务实体：**
- 菜单（每道菜 → 槽位判定 → 归一化 → 标签分类）
- 营收（动态表头解析 → 纯餐费重算 → 多渠道拆分 → 样本掩码生成）

---

## 二、数据契约

| 产出表 | 粒度 | 行数 | 关键字段 |
|--------|------|------|---------|
| `menu_long.csv` | (date, meal, dish_pos) | 2068 | raw_dish, norm_dish, slot, protein_type, cooking_method, soup_type, is_hero |
| `menu_daily_meal.csv` | (date, meal) | 296 | dish_count, norm_dishes_joined, hero_count, soup_type, menu_copy_suspect |
| `revenue_daily.csv` | (date) | 153 | stated_o, recharge, meal_total, lunch/dinner_{instore,waimai,total}, 5 个掩码 |
| `base_aligned_meal.csv` | (date × meal) | 294 | 拼合各餐段营收 + 菜单摘要 + 团餐控制 + 4 个掩码 |

**财务恒等式（逐行）：** `stated_o == meal_total + recharge`（误差 < 1e-6）

**纯餐费口径：** `meal_total = lunch_total + dinner_total`，其中 `lunch_total = lunch_instore + lunch_waimai`，`lunch_instore = l_cash + l_wx + l_ali + l_mkb`

---

## 三、8 条防呆红线（Phase 1 必须全部满足）

1. **原始文件只读：** `data/raw/` 严禁任何脚本写入，所有清洗输出落 `data/processed/`
2. **配置驱动：** 路径、日期、经纬度、替换表、事件日历 —— 任何业务常量都不在 `.py` 里硬编码
3. **列访问严格受限：** 菜单 ETL 只读 A/B/C 三列（`min_col=1, max_col=3`）；营收 ETL 动态读第 5 行子表头做列映射
4. **公式绕过：** 营收表严禁读取第 2 行汇总单元格，所有逐日明细从第 6 行起直接读取
5. **逐行对账：** 每日 revenue 必须满足 `abs(stated_o - (meal_total + recharge)) < 1e-6`，否则断言失败
6. **12 月零容忍：** 任何输出表的 date 字段严禁出现 `2026-12` 前缀，由 pytest 自动守护
7. **分类全覆盖：** `protein_type` / `soup_type` / `cooking_method` 均不得出现空值或 "未分类"，兜底规则必须显式存在
8. **掩码布尔纯净：** 所有样本掩码列（`valid_*`）的值域严格为 `True/False`，严禁 `None`、`NaN`

---

## 四、关键设计决策

### 4.1 营收表头动态映射
- 7/8/9 月：5 渠道列（现金/微信/支付宝/满客宝/外卖）
- 10/11 月：4 渠道列（无支付宝）且外卖位置变了（微信之后）
- **解法：** 读取 row 5 子表头（openpyxl），按 "现金/微信/支付宝/满客宝/外卖" 五个关键词做位置匹配

### 4.2 None → 0 兜底
- 营收为 0 的日子（休店日），原表中所有数值列都是 None 而非 0
- 纯餐费拆分公式遇到 None 时必须归零，否则 `lunch_instore` 会变成 NaN

### 4.3 槽位判定
- 7 道菜日：pos 1-3 meat, 4-6 veg, 7 soup
- 5 道菜日（如重阳节）：pos 1-2 meat, 3-4 veg, 5 soup

### 4.4 菜名归一化执行顺序
1. 剥离空格、中英文逗号
2. 括号内 "不辣" 变体 → `(不辣)`
3. 子串替换（长词优先，避免 `罗卜丝` → `罗` + `卜丝` 的误伤）
4. 汤品后缀归一（仅 soup 槽位：`蛋汤` → `蛋花汤`）

---

## 五、配置文件清单

| 文件 | 内容 |
|------|------|
| `config/project.yaml` | 全局路径、日期范围、经纬度、餐段窗口 |
| `config/dish_dictionary.yaml` | 子串替换表、括号归一、汤品后缀、hero 关键词、3 组分类规则 |
| `config/special_events.yaml` | 休店日、剔除日、团餐日、疑似脉冲、外卖异常、菜单拷贝嫌疑 |

---

## 六、Phase 2 预留接口

- `data/external/`：天气 API 缓存目录（已放 `.gitkeep`）
- `config/project.yaml.location`：中山竹苑经纬度已配置
- `config/project.yaml.weather_windows`：午/晚餐采集窗口已配置
- `base_aligned_meal.csv`：包含所有 Phase 2 建模需要的样本掩码与事件标记

---

## 七、运行与验收

```bash
# Phase 1 一键执行（菜单 ETL → 营收 ETL → 审计报告）
python src/run_phase1.py

# 严格验收（34 项断言必须全绿）
pytest -v tests/test_data_integrity.py

# 审计报告位置
open outputs/reports/m1_data_audit_report.md
```
