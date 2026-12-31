"""Deterministic, full-table Excel (.xlsx) & CSV/TSV data analysis (no arbitrary code execution)."""
from __future__ import annotations

import csv
import io
import math
import re
from collections import defaultdict
from datetime import date, datetime, time as dt_time
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from christmas_eve.document_export import SheetData, export_document_bytes

MAX_ANALYSIS_ROWS = 200_000
MAX_ANALYSIS_COLS = 200
MAX_PREVIEW_ROWS = 50
_EXCEL_ERROR_TOKENS = frozenset({"#DIV/0!", "#N/A", "#NAME?", "#NULL!", "#NUM!", "#REF!", "#VALUE!"})

AnalysisOperation = Literal[
    "overview",
    "summary_stats",
    "group_by",
    "filter_sort",
    "deduplicate",
    "null_stats",
    "change_rate",
]

FilterOp = Literal[
    "eq", "neq", "gt", "gte", "lt", "lte", "contains", "not_contains", "in", "is_null", "not_null"
]


class FilterCondition(BaseModel):
    column: str = Field(min_length=1, max_length=120)
    op: FilterOp = "eq"
    value: Any = None


class TableAnalysisSpec(BaseModel):
    operation: AnalysisOperation = "overview"
    sheet_name: str | None = Field(default=None, max_length=120)
    group_by: list[str] = Field(default_factory=list, max_length=6)
    metric_columns: list[str] = Field(default_factory=list, max_length=20)
    aggregations: list[Literal["sum", "avg", "min", "max", "count"]] = Field(
        default_factory=lambda: ["sum", "avg", "count"], max_length=5
    )
    filters: list[FilterCondition] = Field(default_factory=list, max_length=12)
    sort_by: str | None = Field(default=None, max_length=120)
    sort_order: Literal["asc", "desc"] = "desc"
    dedup_columns: list[str] = Field(default_factory=list, max_length=20)
    base_column: str | None = Field(default=None, max_length=120, description="变化率计算的基准列（如上期销售额）")
    compare_column: str | None = Field(default=None, max_length=120, description="变化率计算的对比列（如本期销售额）")
    label_column: str | None = Field(default=None, max_length=120, description="变化率计算的行标识列（如地区或月份）")
    limit: int = Field(default=30, ge=1, le=200)


def _decode_csv_bytes(data: bytes) -> str:
    for enc in ("utf-8-sig", "utf-8", "gb18030", "utf-16"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def _is_empty_val(v: Any) -> bool:
    if v is None:
        return True
    if isinstance(v, str) and not v.strip():
        return True
    return False


def _serialize_cell_value(v: Any) -> Any:
    """Safely convert date/datetime/time/Excel objects into JSON-serializable primitives without losing meaning."""
    if v is None:
        return None
    if isinstance(v, datetime):
        if v.hour == 0 and v.minute == 0 and v.second == 0 and v.microsecond == 0:
            return v.strftime("%Y-%m-%d")
        return v.strftime("%Y-%m-%d %H:%M:%S")
    if isinstance(v, date):
        return v.strftime("%Y-%m-%d")
    if isinstance(v, dt_time):
        return v.strftime("%H:%M:%S")
    if isinstance(v, (bool, int, float, str)):
        if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
            return None
        return v
    return str(v)


def _format_cell_text(v: Any) -> str:
    sv = _serialize_cell_value(v)
    return "" if sv is None else str(sv).strip()


def _sort_key_non_null(v: Any) -> tuple[int, float, str]:
    """
    Unified, TypeError-proof sort key for non-null mixed values:
    - rank 0: numeric (int / float / numeric string)
    - rank 1: ISO date / datetime
    - rank 2: text / boolean
    Guarantees numbers, dates, and text (e.g. '待定') NEVER crash when sorted together!
    """
    if isinstance(v, (datetime, date)):
        iso = _serialize_cell_value(v)
        return (1, 0.0, str(iso))
    if isinstance(v, bool):
        return (2, 0.0, "是" if v else "否")
    num = _to_number(v)
    if num is not None:
        return (0, num, "")
    s = _format_cell_text(v)
    if re.match(r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}", s):
        return (1, 0.0, s.replace("/", "-"))
    return (2, 0.0, s.lower())


def _stable_sort_nulls_last(items: list[Any], *, extract_val: Any, reverse: bool = False) -> list[Any]:
    """
    Stable sort that NEVER raises TypeError on mixed types AND ALWAYS places null/empty values LAST
    in BOTH ascending AND descending order (Issue 11)!
    """
    non_null = [it for it in items if not _is_empty_val(extract_val(it))]
    nulls = [it for it in items if _is_empty_val(extract_val(it))]
    non_null.sort(key=lambda it: _sort_key_non_null(extract_val(it)), reverse=reverse)
    return non_null + nulls


def _to_number(v: Any) -> float | None:
    if v is None or isinstance(v, (bool, date, datetime, dt_time)):
        return None
    if isinstance(v, (int, float)):
        if math.isnan(v) or math.isinf(v):
            return None
        return float(v)
    s = str(v).strip()
    if not s or s in _EXCEL_ERROR_TOKENS:
        return None
    pct = False
    if s.endswith("%"):
        pct = True
        s = s[:-1].strip()
    s = re.sub(r"^[¥￥$€£]\s*", "", s).replace(",", "")
    try:
        num = float(s)
        if math.isnan(num) or math.isinf(num):
            return None
        return num / 100.0 if pct else num
    except ValueError:
        return None


def _normalize_headers(raw_headers: list[Any]) -> list[str]:
    out: list[str] = []
    seen: dict[str, int] = {}
    for idx, h in enumerate(raw_headers[:MAX_ANALYSIS_COLS], start=1):
        base = re.sub(r"\s+", " ", str(h or "")).strip() or f"列{idx}"
        cnt = seen.get(base, 0)
        seen[base] = cnt + 1
        out.append(base if cnt == 0 else f"{base}_{cnt + 1}")
    return out


def load_full_table(
    data: bytes,
    filename: str,
    *,
    sheet_name: str | None = None,
) -> dict[str, Any]:
    """
    Load FULL rows of an Excel (.xlsx) or CSV/TSV file (up to MAX_ANALYSIS_ROWS),
    bypassing the 300/400-row preview truncation used for prompt display.
    Also detects uncached Excel formulas and error cells honestly.
    """
    ext = Path(filename).suffix.lower()
    anomalies: list[str] = []
    truncated = False
    empty_rows_skipped = 0

    if ext in (".csv", ".tsv"):
        text = _decode_csv_bytes(data)
        delimiter = "\t" if ext == ".tsv" else ","
        if ext == ".csv":
            sample = text[:4096]
            if sample.count(";") > sample.count(",") * 2 and sample.count(",") < 3:
                delimiter = ";"
        reader = csv.reader(io.StringIO(text), delimiter=delimiter)
        raw_header = None
        rows: list[list[Any]] = []
        for raw_row in reader:
            if not any(cell.strip() for cell in raw_row):
                empty_rows_skipped += 1
                continue
            if raw_header is None:
                raw_header = raw_row
                continue
            if len(rows) >= MAX_ANALYSIS_ROWS:
                truncated = True
                break
            rows.append(raw_row[:MAX_ANALYSIS_COLS])

        headers = _normalize_headers(raw_header or [])
        if len(raw_header or []) > MAX_ANALYSIS_COLS:
            anomalies.append(f"列数超过 {MAX_ANALYSIS_COLS} 列上限，仅读取前 {MAX_ANALYSIS_COLS} 列。")
        width = len(headers)
        norm_rows = [
            (r + [""] * (width - len(r)))[:width]
            for r in rows
        ]
        return {
            "filename": Path(filename).name,
            "ext": ext,
            "sheet_name": "CSV",
            "available_sheets": ["CSV"],
            "headers": headers,
            "rows": norm_rows,
            "empty_rows_skipped": empty_rows_skipped,
            "truncated": truncated,
            "anomalies": anomalies,
        }

    if ext == ".xlsx":
        from openpyxl import load_workbook

        wb_val = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
        try:
            sheet_names = list(wb_val.sheetnames)
            if not sheet_names:
                raise ValueError("该 Excel 工作簿中没有任何工作表。")
            chosen = sheet_names[0]
            if sheet_name:
                if sheet_name in sheet_names:
                    chosen = sheet_name
                elif sheet_name.isdigit() and 1 <= int(sheet_name) <= len(sheet_names):
                    chosen = sheet_names[int(sheet_name) - 1]
                else:
                    raise ValueError(f"找不到工作表「{sheet_name}」，可用工作表：{', '.join(sheet_names)}")

            ws = wb_val[chosen]
            raw_header = None
            rows = []
            excel_error_cells = 0
            for raw_row in ws.iter_rows(values_only=True):
                row_vals = list(raw_row[:MAX_ANALYSIS_COLS])
                if not any(not _is_empty_val(c) for c in row_vals):
                    empty_rows_skipped += 1
                    continue
                if raw_header is None:
                    raw_header = row_vals
                    continue
                if len(rows) >= MAX_ANALYSIS_ROWS:
                    truncated = True
                    break
                for v in row_vals:
                    if isinstance(v, str) and v.strip() in _EXCEL_ERROR_TOKENS:
                        excel_error_cells += 1
                rows.append(row_vals)
        finally:
            wb_val.close()

        # Quick formula check (only when file is <= 10 MB and has <= 20,000 rows to stay super fast)
        uncached_formula_count = 0
        if len(data) <= 10 * 1024 * 1024 and len(rows) <= 20_000:
            wb_f = load_workbook(io.BytesIO(data), read_only=True, data_only=False)
            try:
                ws_f = wb_f[chosen]
                data_row_idx = -1
                for raw_row in ws_f.iter_rows(values_only=True):
                    vals = list(raw_row[:MAX_ANALYSIS_COLS])
                    if not any(not _is_empty_val(c) for c in vals):
                        continue
                    data_row_idx += 1
                    if data_row_idx == 0:
                        continue
                    if data_row_idx - 1 >= len(rows):
                        break
                    val_row = rows[data_row_idx - 1]
                    for ci, cell_f in enumerate(vals):
                        if isinstance(cell_f, str) and cell_f.startswith("="):
                            cached = val_row[ci] if ci < len(val_row) else None
                            if cached is None:
                                uncached_formula_count += 1
            finally:
                wb_f.close()

        if excel_error_cells > 0:
            anomalies.append(f"检测到 {excel_error_cells} 个 Excel 错误值单元格（如 #DIV/0! / #VALUE!），数值汇总时已自动跳过。")
        if uncached_formula_count > 0:
            anomalies.append(
                f"检测到 {uncached_formula_count} 个未缓存计算结果的 Excel 公式单元格（需用 Excel 打开并保存以生成缓存值），统计时视为空值。"
            )
        if truncated:
            anomalies.append(f"数据行数超过单次分析上限 {MAX_ANALYSIS_ROWS} 行，仅处理前 {MAX_ANALYSIS_ROWS} 行。")

        headers = _normalize_headers(raw_header or [])
        width = len(headers)
        norm_rows = [
            [_serialize_cell_value(c) for c in (r + [None] * (width - len(r)))[:width]]
            for r in rows
        ]
        return {
            "filename": Path(filename).name,
            "ext": ext,
            "sheet_name": chosen,
            "available_sheets": sheet_names,
            "headers": headers,
            "rows": norm_rows,
            "empty_rows_skipped": empty_rows_skipped,
            "truncated": truncated,
            "anomalies": anomalies,
        }

    raise ValueError(f"表格数据分析仅支持 .xlsx / .csv / .tsv 文件（当前：{ext or '无后缀'}）。")


def _resolve_col(headers: list[str], col_name: str) -> tuple[int, str]:
    if col_name in headers:
        return headers.index(col_name), col_name
    low = col_name.strip().lower()
    for idx, h in enumerate(headers):
        if h.lower() == low:
            return idx, h
    raise ValueError(f"找不到列名「{col_name}」，可用列名：{', '.join(headers)}")


def _row_matches_filter(row: list[Any], col_idx: int, cond: FilterCondition) -> bool:
    val = row[col_idx] if col_idx < len(row) else None
    op = cond.op
    if op == "is_null":
        return _is_empty_val(val)
    if op == "not_null":
        return not _is_empty_val(val)
    if _is_empty_val(val):
        return False

    if op in ("gt", "gte", "lt", "lte"):
        lv = _to_number(val)
        rv = _to_number(cond.value)
        if lv is None or rv is None:
            return False
        if op == "gt":
            return lv > rv
        if op == "gte":
            return lv >= rv
        if op == "lt":
            return lv < rv
        return lv <= rv

    s_val = str(val).strip()
    if op == "in":
        targets = cond.value if isinstance(cond.value, list) else [x.strip() for x in str(cond.value or "").split(",")]
        t_low = {str(x).strip().lower() for x in targets}
        return s_val.lower() in t_low

    s_cmp = str(cond.value if cond.value is not None else "").strip()
    if op == "eq":
        lv, rv = _to_number(val), _to_number(cond.value)
        if lv is not None and rv is not None:
            return math.isclose(lv, rv, rel_tol=1e-9, abs_tol=1e-9)
        return s_val.lower() == s_cmp.lower()
    if op == "neq":
        lv, rv = _to_number(val), _to_number(cond.value)
        if lv is not None and rv is not None:
            return not math.isclose(lv, rv, rel_tol=1e-9, abs_tol=1e-9)
        return s_val.lower() != s_cmp.lower()
    if op == "contains":
        return s_cmp.lower() in s_val.lower()
    if op == "not_contains":
        return s_cmp.lower() not in s_val.lower()
    return False


def _detect_numeric_columns(headers: list[str], rows: list[list[Any]]) -> list[str]:
    sample = rows[: min(len(rows), 200)]
    numeric_cols: list[str] = []
    for ci, h in enumerate(headers):
        non_empty = 0
        num_ok = 0
        for r in sample:
            v = r[ci] if ci < len(r) else None
            if _is_empty_val(v):
                continue
            non_empty += 1
            if _to_number(v) is not None:
                num_ok += 1
        if non_empty > 0 and (num_ok / non_empty) >= 0.7:
            numeric_cols.append(h)
    return numeric_cols


def _round_num(v: float | None) -> float | None:
    if v is None:
        return None
    if abs(v - round(v)) < 1e-9:
        return float(int(round(v)))
    return round(v, 4)


def analyze_table_bytes(
    data: bytes,
    filename: str,
    spec: TableAnalysisSpec | dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Run deterministic local table analysis on FULL Excel/CSV data and return structured
    results + exportable SheetData + full transparency metadata.
    """
    parsed_spec = spec if isinstance(spec, TableAnalysisSpec) else TableAnalysisSpec.model_validate(spec or {})
    loaded = load_full_table(data, filename, sheet_name=parsed_spec.sheet_name)
    headers: list[str] = loaded["headers"]
    all_rows: list[list[Any]] = loaded["rows"]
    anomalies: list[str] = list(loaded["anomalies"])
    ignored_reasons: list[str] = []
    ignored_rows_count = int(loaded["empty_rows_skipped"])
    if loaded["empty_rows_skipped"] > 0:
        ignored_reasons.append(f"跳过 {loaded['empty_rows_skipped']} 个全空行")

    if not headers:
        raise ValueError("该表格缺少表头或没有任何数据行。")

    # Apply filters first (works across ALL operations!)
    working_rows = all_rows
    columns_used: list[str] = []
    if parsed_spec.filters:
        resolved_filters = [(_resolve_col(headers, f.column), f) for f in parsed_spec.filters]
        for (_, cname), _ in resolved_filters:
            if cname not in columns_used:
                columns_used.append(cname)
        filtered = [
            r for r in working_rows
            if all(_row_matches_filter(r, cidx, cond) for (cidx, _), cond in resolved_filters)
        ]
        filtered_out = len(working_rows) - len(filtered)
        if filtered_out > 0:
            ignored_rows_count += filtered_out
            ignored_reasons.append(f"按条件筛选排除了 {filtered_out} 行")
        working_rows = filtered

    op = parsed_spec.operation
    result_headers: list[str] = []
    result_rows: list[list[Any]] = []
    summary_payload: dict[str, Any] = {}

    if op == "overview" or op == "null_stats":
        columns_used = list(headers)
        col_stats: list[dict[str, Any]] = []
        result_headers = ["列名", "非空行数", "空值行数", "空值占比", "数值有效数", "求和", "平均值", "最小值", "最大值"]
        for ci, h in enumerate(headers):
            non_null = 0
            null_cnt = 0
            nums: list[float] = []
            for r in working_rows:
                v = r[ci] if ci < len(r) else None
                if _is_empty_val(v):
                    null_cnt += 1
                else:
                    non_null += 1
                    n = _to_number(v)
                    if n is not None:
                        nums.append(n)
            total_r = len(working_rows)
            null_rate = f"{(null_cnt / total_r * 100):.1f}%" if total_r > 0 else "0.0%"
            s_val = _round_num(sum(nums)) if nums else None
            avg_val = _round_num(sum(nums) / len(nums)) if nums else None
            min_val = _round_num(min(nums)) if nums else None
            max_val = _round_num(max(nums)) if nums else None
            col_stats.append(
                {
                    "column": h,
                    "non_null": non_null,
                    "null_count": null_cnt,
                    "null_rate": null_rate,
                    "numeric_count": len(nums),
                    "sum": s_val,
                    "avg": avg_val,
                    "min": min_val,
                    "max": max_val,
                }
            )
            result_rows.append(
                [h, non_null, null_cnt, null_rate, len(nums), s_val, avg_val, min_val, max_val]
            )
        summary_payload = {"columns": col_stats}

    elif op == "summary_stats":
        target_cols = parsed_spec.metric_columns or _detect_numeric_columns(headers, working_rows)
        if not target_cols:
            raise ValueError("未找到可计算的数值列，请通过 metric_columns 指定需要统计的列名。")
        resolved = [_resolve_col(headers, c) for c in target_cols]
        for _, cname in resolved:
            if cname not in columns_used:
                columns_used.append(cname)
        stats_list = []
        result_headers = ["字段", "有效数值行", "非数值或空值跳过", "求和", "平均值", "最小值", "最大值"]
        for ci, cname in resolved:
            nums: list[float] = []
            skipped = 0
            for r in working_rows:
                n = _to_number(r[ci] if ci < len(r) else None)
                if n is None:
                    skipped += 1
                else:
                    nums.append(n)
            if skipped > 0:
                ignored_reasons.append(f"字段「{cname}」有 {skipped} 行为空或非数值，聚合计算已跳过")
            item = {
                "column": cname,
                "count": len(nums),
                "skipped_non_numeric": skipped,
                "sum": _round_num(sum(nums)) if nums else None,
                "avg": _round_num(sum(nums) / len(nums)) if nums else None,
                "min": _round_num(min(nums)) if nums else None,
                "max": _round_num(max(nums)) if nums else None,
            }
            stats_list.append(item)
            result_rows.append([cname, item["count"], skipped, item["sum"], item["avg"], item["min"], item["max"]])
        summary_payload = {"stats": stats_list}

    elif op == "group_by":
        if not parsed_spec.group_by:
            raise ValueError("分类汇总（group_by）必须至少指定一个分组列。")
        g_resolved = [_resolve_col(headers, c) for c in parsed_spec.group_by]
        g_indices = [idx for idx, _ in g_resolved]
        g_names = [nm for _, nm in g_resolved]

        m_cols = parsed_spec.metric_columns or [c for c in _detect_numeric_columns(headers, working_rows) if c not in g_names][:3]
        m_resolved = [_resolve_col(headers, c) for c in m_cols]
        m_indices = [idx for idx, _ in m_resolved]
        m_names = [nm for _, nm in m_resolved]

        for nm in g_names + m_names:
            if nm not in columns_used:
                columns_used.append(nm)

        buckets: dict[tuple[str, ...], list[list[Any]]] = defaultdict(list)
        for r in working_rows:
            key = tuple(
                ("（空值）" if _is_empty_val(r[gi]) else str(r[gi]).strip())
                for gi in g_indices
            )
            buckets[key].append(r)

        aggs = parsed_spec.aggregations or ["sum", "avg", "count"]
        result_headers = list(g_names) + ["记录数", "记录占比"]
        metric_totals: dict[str, float] = {mn: 0.0 for mn in m_names}
        non_numeric_skips: dict[str, int] = {mn: 0 for mn in m_names}

        group_records: list[dict[str, Any]] = []
        for mn, mi in zip(m_names, m_indices):
            for agg in aggs:
                if agg == "count":
                    continue
                label = {"sum": "求和", "avg": "平均值", "min": "最小值", "max": "最大值"}[agg]
                result_headers.append(f"{mn}_{label}")
            if "sum" in aggs:
                result_headers.append(f"{mn}_占比")

        # Precompute grand totals for share %
        for mi, mn in zip(m_indices, m_names):
            tot = 0.0
            for r in working_rows:
                n = _to_number(r[mi])
                if n is not None:
                    tot += n
                else:
                    non_numeric_skips[mn] += 1
            metric_totals[mn] = tot
            if non_numeric_skips[mn] > 0:
                ignored_reasons.append(f"字段「{mn}」有 {non_numeric_skips[mn]} 行为空或非数值，已跳过")

        total_rows_n = len(working_rows) or 1
        for key, b_rows in buckets.items():
            rec: dict[str, Any] = {gn: kv for gn, kv in zip(g_names, key)}
            rec["记录数"] = len(b_rows)
            rec["记录占比"] = f"{(len(b_rows) / total_rows_n * 100):.2f}%"
            row_out: list[Any] = list(key) + [len(b_rows), rec["记录占比"]]
            for mi, mn in zip(m_indices, m_names):
                nums = [n for r in b_rows if (n := _to_number(r[mi])) is not None]
                s_val = _round_num(sum(nums)) if nums else 0.0
                for agg in aggs:
                    if agg == "count":
                        continue
                    if agg == "sum":
                        val = s_val
                    elif agg == "avg":
                        val = _round_num(sum(nums) / len(nums)) if nums else None
                    elif agg == "min":
                        val = _round_num(min(nums)) if nums else None
                    else:
                        val = _round_num(max(nums)) if nums else None
                    label = {"sum": "求和", "avg": "平均值", "min": "最小值", "max": "最大值"}[agg]
                    rec[f"{mn}_{label}"] = val
                    row_out.append(val)
                if "sum" in aggs:
                    share = f"{(s_val / metric_totals[mn] * 100):.2f}%" if metric_totals[mn] else "0.00%"
                    rec[f"{mn}_占比"] = share
                    row_out.append(share)
            group_records.append(rec)
            result_rows.append(row_out)

        # Sort grouped rows
        sort_col = parsed_spec.sort_by
        if sort_col and sort_col in result_headers:
            s_idx = result_headers.index(sort_col)
        elif m_names and f"{m_names[0]}_求和" in result_headers:
            s_idx = result_headers.index(f"{m_names[0]}_求和")
        else:
            s_idx = len(g_names)  # sort by 记录数
        rev = parsed_spec.sort_order == "desc"
        paired = list(zip(result_rows, group_records))
        paired = _stable_sort_nulls_last(paired, extract_val=lambda item: item[0][s_idx], reverse=rev)
        result_rows = [p[0] for p in paired]
        group_records = [p[1] for p in paired]
        summary_payload = {
            "group_count": len(group_records),
            "groups": group_records[: parsed_spec.limit],
        }

    elif op == "filter_sort":
        columns_used = list(headers)
        rows_out = list(working_rows)
        if parsed_spec.sort_by:
            s_idx, s_name = _resolve_col(headers, parsed_spec.sort_by)
            if s_name not in columns_used:
                columns_used.append(s_name)
            rev = parsed_spec.sort_order == "desc"
            rows_out = _stable_sort_nulls_last(rows_out, extract_val=lambda r: r[s_idx], reverse=rev)
        result_headers = list(headers)
        result_rows = rows_out
        summary_payload = {
            "matched_rows": len(rows_out),
            "preview_rows": [dict(zip(headers, [_serialize_cell_value(c) for c in r])) for r in rows_out[: parsed_spec.limit]],
        }

    elif op == "deduplicate":
        target_cols = parsed_spec.dedup_columns or headers
        resolved = [_resolve_col(headers, c) for c in target_cols]
        idxs = [i for i, _ in resolved]
        columns_used = [nm for _, nm in resolved]
        seen_keys: set[tuple[str, ...]] = set()
        unique_rows: list[list[Any]] = []
        dup_count = 0
        for r in working_rows:
            k = tuple("" if _is_empty_val(r[i]) else str(r[i]).strip() for i in idxs)
            if k in seen_keys:
                dup_count += 1
            else:
                seen_keys.add(k)
                unique_rows.append(r)
        result_headers = list(headers)
        result_rows = unique_rows
        summary_payload = {
            "before_rows": len(working_rows),
            "unique_rows": len(unique_rows),
            "duplicates_removed": dup_count,
            "preview_rows": [dict(zip(headers, [_serialize_cell_value(c) for c in r])) for r in unique_rows[: parsed_spec.limit]],
        }

    elif op == "change_rate":
        if not parsed_spec.base_column or not parsed_spec.compare_column:
            raise ValueError("变化率计算（change_rate）必须指定 base_column（基准列）与 compare_column（对比列）。")
        b_idx, b_name = _resolve_col(headers, parsed_spec.base_column)
        c_idx, c_name = _resolve_col(headers, parsed_spec.compare_column)
        l_idx, l_name = _resolve_col(headers, parsed_spec.label_column) if parsed_spec.label_column else (0, headers[0])
        for nm in (l_name, b_name, c_name):
            if nm not in columns_used:
                columns_used.append(nm)
        result_headers = [l_name, b_name, c_name, "变化量", "变化率"]
        zero_base_cnt = 0
        invalid_cnt = 0
        change_items = []
        for r in working_rows:
            lbl = _format_cell_text(r[l_idx]) if l_idx < len(r) else ""
            bv = _to_number(r[b_idx])
            cv = _to_number(r[c_idx])
            if bv is None or cv is None:
                invalid_cnt += 1
                continue
            delta = _round_num(cv - bv)
            if bv == 0:
                zero_base_cnt += 1
                rate_str = "基准为0（无法计算）"
            else:
                rate_str = f"{((cv - bv) / abs(bv) * 100):+.2f}%"
            result_rows.append([lbl, _round_num(bv), _round_num(cv), delta, rate_str])
            change_items.append({l_name: lbl, b_name: _round_num(bv), c_name: _round_num(cv), "变化量": delta, "变化率": rate_str})
        if invalid_cnt > 0:
            ignored_rows_count += invalid_cnt
            ignored_reasons.append(f"{invalid_cnt} 行缺少有效数值，变化率计算已跳过")
        if zero_base_cnt > 0:
            anomalies.append(f"有 {zero_base_cnt} 行基准列为 0，已标明无法计算百分比变化率。")
        summary_payload = {"rows": change_items[: parsed_spec.limit], "total_calculated": len(change_items)}

    preview_truncated = len(result_rows) > parsed_spec.limit
    return {
        "filename": loaded["filename"],
        "operation": op,
        "sheet_name": loaded["sheet_name"],
        "available_sheets": loaded["available_sheets"],
        "all_columns": headers,
        "columns_used": columns_used,
        "total_rows_loaded": len(all_rows),
        "rows_processed": len(working_rows),
        "ignored_rows_count": ignored_rows_count,
        "ignored_reasons": ignored_reasons,
        "truncated": bool(loaded["truncated"]),
        "preview_truncated": preview_truncated,
        "total_result_rows": len(result_rows),
        "anomalies": anomalies,
        "summary": summary_payload,
        "table_headers": result_headers,
        "table_rows_preview": [[_serialize_cell_value(c) for c in r] for r in result_rows[: parsed_spec.limit]],
        "_full_sheet": SheetData(name=f"{op}_结果", headers=result_headers, rows=result_rows),
    }


def export_analysis_result_bytes(
    analysis_result: dict[str, Any],
    *,
    fmt: Literal["xlsx", "csv"] = "xlsx",
) -> tuple[str, str, bytes]:
    sheet: SheetData = analysis_result["_full_sheet"]
    meta_sheet = SheetData(
        name="分析说明",
        headers=["项目", "内容"],
        rows=[
            ["源文件", analysis_result["filename"]],
            ["工作表", analysis_result["sheet_name"]],
            ["分析类型", analysis_result["operation"]],
            ["总读取行数", analysis_result["total_rows_loaded"]],
            ["实际参与计算行数", analysis_result["rows_processed"]],
            ["使用字段", ", ".join(analysis_result["columns_used"])],
            ["忽略行数", analysis_result["ignored_rows_count"]],
            ["忽略原因", "；".join(analysis_result["ignored_reasons"]) or "无"],
            ["数据是否截断", "是" if analysis_result["truncated"] else "否"],
            ["异常与公式提示", "；".join(analysis_result["anomalies"]) or "无"],
        ],
    )
    stem = Path(analysis_result["filename"]).stem
    title = f"{stem}-分析结果"
    return export_document_bytes(
        fmt,
        title=title,
        sheets=[sheet, meta_sheet] if fmt == "xlsx" else [sheet],
    )
