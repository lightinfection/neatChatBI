"""数据可视化工具 - 生成 ECharts 配置 JSON"""

from langchain_core.tools import tool
from typing import List, Dict, Any, Optional
import json


@tool
def generate_echarts_config(
    data: List[Dict[str, Any]],
    columns: List[str],
    chart_type: str = "auto",
    x_column: Optional[str] = None,
    y_columns: Optional[List[str]] = None,
    title: Optional[str] = None,
) -> dict:
    """
    根据数据生成 ECharts 配置 JSON。
    
    Args:
        data: 数据列表，每个元素是一个字典
        columns: 列名列表
        chart_type: 图表类型（bar, line, pie, scatter, auto）
        x_column: X 轴列名
        y_columns: Y 轴列名列表
        title: 图表标题
        
    Returns:
        包含 ECharts 配置的字典：
        - config: ECharts 配置 JSON
        - chart_type: 实际使用的图表类型
        - error: 如果有错误，错误信息
    """
    if not data or not columns:
        return {
            "config": None,
            "chart_type": chart_type,
            "error": "数据或列名为空",
        }
    
    try:
        # 自动选择图表类型
        if chart_type == "auto":
            if len(columns) == 2:
                # 两个列：可能是柱状图或折线图
                chart_type = "bar"
            elif len(columns) >= 3:
                # 多个列：可能是多系列图表
                chart_type = "bar"
            else:
                chart_type = "bar"
        
        # 自动选择 X 和 Y 轴
        if x_column is None:
            x_column = columns[0] if columns else None
        if y_columns is None:
            y_columns = columns[1:] if len(columns) > 1 else columns
        
        # 准备数据
        x_data = [row.get(x_column) for row in data if x_column in row]
        
        # 生成 ECharts 配置
        if chart_type == "bar":
            config = _generate_bar_chart(data, columns, x_column, y_columns, title)
        elif chart_type == "line":
            config = _generate_line_chart(data, columns, x_column, y_columns, title)
        elif chart_type == "pie":
            config = _generate_pie_chart(data, columns, x_column, y_columns, title)
        elif chart_type == "scatter":
            config = _generate_scatter_chart(data, columns, x_column, y_columns, title)
        else:
            config = _generate_bar_chart(data, columns, x_column, y_columns, title)
        
        return {
            "config": config,
            "chart_type": chart_type,
            "error": None,
        }
    except Exception as e:
        return {
            "config": None,
            "chart_type": chart_type,
            "error": f"生成图表配置时出错: {str(e)}",
        }


def _generate_bar_chart(
    data: List[Dict],
    columns: List[str],
    x_column: str,
    y_columns: List[str],
    title: Optional[str],
) -> Dict[str, Any]:
    """生成柱状图配置"""
    x_data = [str(row.get(x_column, "")) for row in data]
    
    series = []
    for y_col in y_columns:
        y_data = [row.get(y_col, 0) for row in data]
        # 尝试转换为数值
        try:
            y_data = [float(val) if val is not None else 0 for val in y_data]
        except (ValueError, TypeError):
            y_data = [0] * len(y_data)
        
        series.append({
            "name": y_col,
            "type": "bar",
            "data": y_data,
        })
    
    return {
        "title": {
            "text": title or f"{x_column} vs {', '.join(y_columns)}",
            "left": "center",
        },
        "tooltip": {
            "trigger": "axis",
        },
        "legend": {
            "data": y_columns,
            "top": "10%",
        },
        "xAxis": {
            "type": "category",
            "data": x_data,
        },
        "yAxis": {
            "type": "value",
        },
        "series": series,
    }


def _generate_line_chart(
    data: List[Dict],
    columns: List[str],
    x_column: str,
    y_columns: List[str],
    title: Optional[str],
) -> Dict[str, Any]:
    """生成折线图配置"""
    x_data = [str(row.get(x_column, "")) for row in data]
    
    series = []
    for y_col in y_columns:
        y_data = [row.get(y_col, 0) for row in data]
        try:
            y_data = [float(val) if val is not None else 0 for val in y_data]
        except (ValueError, TypeError):
            y_data = [0] * len(y_data)
        
        series.append({
            "name": y_col,
            "type": "line",
            "data": y_data,
        })
    
    return {
        "title": {
            "text": title or f"{x_column} vs {', '.join(y_columns)}",
            "left": "center",
        },
        "tooltip": {
            "trigger": "axis",
        },
        "legend": {
            "data": y_columns,
            "top": "10%",
        },
        "xAxis": {
            "type": "category",
            "data": x_data,
        },
        "yAxis": {
            "type": "value",
        },
        "series": series,
    }


def _generate_pie_chart(
    data: List[Dict],
    columns: List[str],
    x_column: str,
    y_columns: List[str],
    title: Optional[str],
) -> Dict[str, Any]:
    """生成饼图配置"""
    if not y_columns:
        y_columns = [columns[1]] if len(columns) > 1 else [columns[0]]
    
    y_col = y_columns[0]
    pie_data = []
    for row in data:
        name = str(row.get(x_column, ""))
        value = row.get(y_col, 0)
        try:
            value = float(value) if value is not None else 0
        except (ValueError, TypeError):
            value = 0
        pie_data.append({"name": name, "value": value})
    
    return {
        "title": {
            "text": title or f"{x_column} 分布",
            "left": "center",
        },
        "tooltip": {
            "trigger": "item",
        },
        "series": [
            {
                "name": y_col,
                "type": "pie",
                "radius": "50%",
                "data": pie_data,
                "emphasis": {
                    "itemStyle": {
                        "shadowBlur": 10,
                        "shadowOffsetX": 0,
                        "shadowColor": "rgba(0, 0, 0, 0.5)",
                    },
                },
            },
        ],
    }


def _generate_scatter_chart(
    data: List[Dict],
    columns: List[str],
    x_column: str,
    y_columns: List[str],
    title: Optional[str],
) -> Dict[str, Any]:
    """生成散点图配置"""
    if not y_columns:
        y_columns = [columns[1]] if len(columns) > 1 else [columns[0]]
    
    y_col = y_columns[0]
    scatter_data = []
    for row in data:
        x_val = row.get(x_column, 0)
        y_val = row.get(y_col, 0)
        try:
            x_val = float(x_val) if x_val is not None else 0
            y_val = float(y_val) if y_val is not None else 0
        except (ValueError, TypeError):
            continue
        scatter_data.append([x_val, y_val])
    
    return {
        "title": {
            "text": title or f"{x_column} vs {y_col}",
            "left": "center",
        },
        "tooltip": {
            "trigger": "item",
        },
        "xAxis": {
            "type": "value",
            "name": x_column,
        },
        "yAxis": {
            "type": "value",
            "name": y_col,
        },
        "series": [
            {
                "name": f"{x_column} vs {y_col}",
                "type": "scatter",
                "data": scatter_data,
            },
        ],
    }


# 导出工具实例
visualization_tool = generate_echarts_config
