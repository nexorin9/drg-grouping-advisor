"""
DRG 分组结果报告生成器

将分组结果输出为格式化的 HTML 页面
"""

import json
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional, Union
from jinja2 import Environment, FileSystemLoader, select_autoescape

from .models import (
    PatientCase,
    DRGResult,
    ErrorResult,
    GroupConfidence,
    Diagnosis,
    Procedure,
    Demographics
)


class HTMLReportGenerator:
    """HTML 报告生成器"""

    def __init__(
        self,
        template_dir: Optional[str] = None,
        output_dir: str = "reports"
    ):
        """
        初始化报告生成器

        Args:
            template_dir: 模板目录路径，默认为 templates/
            output_dir: 输出目录路径
        """
        if template_dir is None:
            # 默认使用项目根目录的 templates
            template_dir = Path(__file__).parent.parent / "templates"
        else:
            template_dir = Path(template_dir)

        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # 初始化 Jinja2 环境
        self.env = Environment(
            loader=FileSystemLoader(str(template_dir)),
            autoescape=select_autoescape(['html', 'xml'])
        )

        # 注册自定义过滤器
        self.env.filters['to_json'] = lambda v: json.dumps(v, ensure_ascii=False, indent=2)
        self.env.filters['format_percent'] = lambda v: f"{v * 100:.1f}%" if isinstance(v, (int, float)) else str(v)

    def generate_summary_table(self, results: List[Dict[str, Any]]) -> str:
        """
        生成分组汇总表（HTML 表格）

        Args:
            results: 分组结果列表

        Returns:
            HTML 表格字符串
        """
        if not results:
            return "<p class='no-data'>暂无数据</p>"

        headers = ["患者ID", "主诊断", "DRG代码", "DRG名称", "MDC", "置信度", "状态"]
        rows = []

        for result in results:
            case_id = result.get("case_id", result.get("patient_id", ""))
            main_diag = result.get("main_diagnosis", "")
            drg_code = result.get("drg_code", "-")
            drg_name = result.get("drg_name", "-")
            mdc = result.get("mdc_code", "-")
            confidence = result.get("confidence", None)
            status = "成功" if result.get("success", True) else "失败"

            conf_str = f"{confidence * 100:.1f}%" if confidence else "-"

            # 状态样式
            status_class = "status-success" if status == "成功" else "status-error"
            rows.append(f"""
                <tr>
                    <td>{case_id}</td>
                    <td>{main_diag}</td>
                    <td><code>{drg_code}</code></td>
                    <td>{drg_name}</td>
                    <td>{mdc}</td>
                    <td>{conf_str}</td>
                    <td><span class="{status_class}">{status}</span></td>
                </tr>
            """)

        header_html = "".join(f"<th>{h}</th>" for h in headers)
        rows_html = "".join(rows)

        return f"""
            <table class="summary-table">
                <thead>
                    <tr>{header_html}</tr>
                </thead>
                <tbody>
                    {rows_html}
                </tbody>
            </table>
        """

    def generate_grouping_basis(self, case: PatientCase, result: DRGResult) -> str:
        """
        生成分组依据说明

        Args:
            case: 患者案例
            result: 分组结果

        Returns:
            HTML 格式的分组依据说明
        """
        # 诊断列表
        diag_html = ""
        for diag in case.diagnoses:
            marker = " [主诊断]" if diag.is_main else ""
            diag_html += f"<li><code>{diag.code}</code> {diag.name}{marker}</li>"

        # 手术列表
        proc_section = ""
        if case.procedures:
            proc_html = ""
            for proc in case.procedures:
                proc_html += f"<li><code>{proc.code}</code> {proc.name} ({proc.timing})</li>"
            proc_section = f"""
                <div class="basis-section">
                    <h4>手术/操作信息</h4>
                    <ul class="procedure-list">
                        {proc_html}
                    </ul>
                </div>
            """

        # 人口学信息
        demo_html = ""
        if case.demographics:
            demo = case.demographics
            demo_items = []
            demo_items.append(f"<li>年龄: {demo.age}岁</li>")
            demo_items.append(f"<li>性别: {demo.gender}</li>")
            if demo.weight:
                demo_items.append(f"<li>体重: {demo.weight}kg</li>")
            if demo.admission_type:
                demo_items.append(f"<li>入院类型: {demo.admission_type}</li>")
            demo_html = "".join(demo_items)

        # 分组依据
        basis_text = result.grouping_basis or "根据主要诊断和手术操作匹配 DRG 分组规则"

        # 备选分组
        alt_groups = ""
        if result.alternative_groups:
            alt_rows = []
            for alt in result.alternative_groups:
                alt_code = alt.get("drg_code", "-")
                alt_name = alt.get("drg_name", "-")
                alt_reason = alt.get("reason", "")
                alt_rows.append(f"""
                    <tr>
                        <td><code>{alt_code}</code></td>
                        <td>{alt_name}</td>
                        <td>{alt_reason}</td>
                    </tr>
                """)
            alt_groups = f"""
                <div class="alternative-groups">
                    <h4>备选分组</h4>
                    <table class="alt-table">
                        <thead>
                            <tr><th>DRG代码</th><th>DRG名称</th><th>差异原因</th></tr>
                        </thead>
                        <tbody>
                            {"".join(alt_rows)}
                        </tbody>
                    </table>
                </div>
            """

        return f"""
            <div class="grouping-basis">
                <div class="basis-section">
                    <h4>患者信息</h4>
                    <ul class="info-list">
                        {demo_html}
                    </ul>
                </div>

                <div class="basis-section">
                    <h4>诊断信息</h4>
                    <ul class="diagnosis-list">
                        {diag_html}
                    </ul>
                </div>

                {proc_section}

                <div class="basis-section">
                    <h4>分组依据</h4>
                    <p class="basis-text">{basis_text}</p>
                </div>

                <div class="basis-section">
                    <h4>分组结果</h4>
                    <div class="result-box">
                        <div class="result-item">
                            <span class="label">MDC:</span>
                            <span class="value"><code>{result.mdc_code}</code> {result.mdc_name}</span>
                        </div>
                        <div class="result-item">
                            <span class="label">ADRG:</span>
                            <span class="value"><code>{result.adrg_code}</code> {result.adrg_name}</span>
                        </div>
                        <div class="result-item">
                            <span class="label">DRG:</span>
                            <span class="value"><code>{result.drg_code}</code> {result.drg_name}</span>
                        </div>
                    </div>
                </div>

                {alt_groups}
            </div>
        """

    def generate_alternative_comparison(
        self,
        result: DRGResult,
        confidence: Optional[GroupConfidence] = None
    ) -> str:
        """
        生成备选分组比较

        Args:
            result: 当前分组结果
            confidence: 置信度信息

        Returns:
            HTML 格式的备选分组比较
        """
        if not result.alternative_groups:
            return "<p class='no-alternatives'>无备选分组</p>"

        rows = []
        for i, alt in enumerate(result.alternative_groups, 1):
            alt_code = alt.get("drg_code", "-")
            alt_name = alt.get("drg_name", "-")
            alt_reason = alt.get("reason", "")
            alt_mdc = alt.get("mdc_code", "-")

            # 与主分组差异
            diff_with_main = ""
            if alt_code != result.drg_code:
                diff_with_main = f"与主分组 <code>{result.drg_code}</code> 的差异: {alt_reason}"

            rows.append(f"""
                <tr>
                    <td>{i}</td>
                    <td><code>{alt_code}</code></td>
                    <td>{alt_name}</td>
                    <td>{alt_mdc}</td>
                    <td>{alt_reason}</td>
                    <td>{diff_with_main}</td>
                </tr>
            """)

        # 置信度说明
        confidence_info = ""
        if confidence:
            conf_pct = f"{confidence.confidence * 100:.1f}%"
            features_html = "".join(f"<p>关键特征: {k} = {v}</p>" for k, v in confidence.features.items())
            explanation_html = f"<p class='explanation'>{confidence.explanation}</p>" if confidence.explanation else ""
            confidence_info = f"""
                <div class="confidence-info">
                    <h4>置信度评估</h4>
                    <div class="confidence-bar">
                        <div class="confidence-fill" style="width: {conf_pct}"></div>
                    </div>
                    <p>置信度: <strong>{conf_pct}</strong></p>
                    <p>评估方法: {confidence.model_used}</p>
                    {features_html}
                    {explanation_html}
                </div>
            """

        return f"""
            <div class="alternative-comparison">
                <table class="comparison-table">
                    <thead>
                        <tr>
                            <th>#</th>
                            <th>DRG代码</th>
                            <th>DRG名称</th>
                            <th>MDC</th>
                            <th>差异原因</th>
                            <th>与主分组对比</th>
                        </tr>
                    </thead>
                    <tbody>
                        {"".join(rows)}
                    </tbody>
                </table>
                {confidence_info}
            </div>
        """

    def generate_case_detail(self, case: PatientCase) -> str:
        """
        生成单个案例的详细信息

        Args:
            case: 患者案例

        Returns:
            HTML 格式的案例详情
        """
        # 基本信息
        basic_info = f"""
            <tr><td>案例ID</td><td>{case.id}</td></tr>
            <tr><td>医院</td><td>{case.hospital_name or "-"}</td></tr>
            <tr><td>入院日期</td><td>{case.admission_date or "-"}</td></tr>
            <tr><td>出院日期</td><td>{case.discharge_date or "-"}</td></tr>
            <tr><td>总费用</td><td>{f"¥{case.total_cost:,.2f}" if case.total_cost else "-"}</td></tr>
        """

        # 诊断详情
        diag_rows = []
        for diag in case.diagnoses:
            marker = " [主诊断]" if diag.is_main else ""
            diag_rows.append(f"""
                <tr>
                    <td><code>{diag.code}</code></td>
                    <td>{diag.name}</td>
                    <td>{"是" if diag.is_main else "否"}</td>
                </tr>
            """)
        diag_rows_html = "".join(diag_rows) if diag_rows else "<tr><td colspan='3'>无诊断</td></tr>"

        # 手术详情
        proc_rows = []
        for proc in case.procedures:
            proc_rows.append(f"""
                <tr>
                    <td><code>{proc.code}</code></td>
                    <td>{proc.name}</td>
                    <td>{proc.timing}</td>
                </tr>
            """)
        proc_rows_html = "".join(proc_rows) if proc_rows else "<tr><td colspan='3'>无手术</td></tr>"

        return f"""
            <div class="case-detail">
                <h3>案例详情: {case.id}</h3>
                <table class="detail-table">
                    <caption>基本信息</caption>
                    {basic_info}
                </table>

                <table class="detail-table">
                    <caption>诊断列表 ({len(case.diagnoses)} 项)</caption>
                    <thead>
                        <tr><th>编码</th><th>名称</th><th>主诊断</th></tr>
                    </thead>
                    <tbody>
                        {diag_rows_html}
                    </tbody>
                </table>

                <table class="detail-table">
                    <caption>手术/操作列表 ({len(case.procedures)} 项)</caption>
                    <thead>
                        <tr><th>编码</th><th>名称</th><th>时机</th></tr>
                    </thead>
                    <tbody>
                        {proc_rows_html}
                    </tbody>
                </table>
            </div>
        """

    def generate_batch_summary(self, cases: List[PatientCase], results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        生成批量处理的汇总统计

        Args:
            cases: 患者案例列表
            results: 分组结果列表

        Returns:
            汇总统计数据字典
        """
        total = len(cases)
        success_count = sum(1 for r in results if r.get("success", True))
        error_count = total - success_count

        # MDC 分布
        mdc_distribution = {}
        # DRG 分布
        drg_distribution = {}

        for r in results:
            if r.get("success", True):
                mdc = r.get("mdc_code", "Unknown")
                drg = r.get("drg_code", "Unknown")
                mdc_distribution[mdc] = mdc_distribution.get(mdc, 0) + 1
                drg_distribution[drg] = drg_distribution.get(drg, 0) + 1

        return {
            "total_cases": total,
            "success_count": success_count,
            "error_count": error_count,
            "success_rate": success_count / total if total > 0 else 0,
            "mdc_distribution": mdc_distribution,
            "drg_distribution": drg_distribution
        }

    def generate_html(
        self,
        cases: List[PatientCase],
        results: List[Dict[str, Any]],
        title: str = "DRG 分组结果报告",
        output_filename: Optional[str] = None
    ) -> str:
        """
        生成完整的 HTML 报告

        Args:
            cases: 患者案例列表
            results: 分组结果列表
            title: 报告标题
            output_filename: 输出文件名

        Returns:
            生成的 HTML 文件路径
        """
        # 加载模板
        template = self.env.get_template("report_template.html")

        # 生成汇总统计
        summary_stats = self.generate_batch_summary(cases, results)

        # 生成汇总表
        summary_table = self.generate_summary_table(results)

        # 生成案例详情列表
        case_details = []
        for case in cases:
            # 找到对应的结果
            result_data = next(
                (r for r in results if r.get("case_id") == case.id or r.get("patient_id") == case.id),
                None
            )

            if result_data and result_data.get("success", True):
                drg_result = DRGResult.from_dict(result_data.get("drg_result", {}))
                confidence = None
                if result_data.get("confidence"):
                    confidence = GroupConfidence.from_dict(result_data.get("confidence"))

                detail = {
                    "case": case,
                    "result": drg_result,
                    "confidence": confidence,
                    "basis_html": self.generate_grouping_basis(case, drg_result),
                    "alternative_html": self.generate_alternative_comparison(drg_result, confidence)
                }
            else:
                error_result = ErrorResult(
                    error_code=result_data.get("error_code", "Unknown") if result_data else "Unknown",
                    error_message=result_data.get("error_message", "未知错误") if result_data else "未知错误",
                    case_id=case.id
                )
                detail = {
                    "case": case,
                    "result": error_result,
                    "confidence": None,
                    "basis_html": f"<p class='error'>分组失败: {error_result.error_message}</p>",
                    "alternative_html": ""
                }
            case_details.append(detail)

        # 渲染模板
        html_content = template.render(
            title=title,
            generated_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            summary_stats=summary_stats,
            summary_table=summary_table,
            case_details=case_details,
            total_cases=len(cases),
            success_cases=summary_stats["success_count"],
            error_cases=summary_stats["error_count"]
        )

        # 保存文件
        if output_filename is None:
            output_filename = f"drg_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html"

        output_path = self.output_dir / output_filename
        output_path.write_text(html_content, encoding="utf-8")

        return str(output_path)

    def generate_single_case_html(
        self,
        case: PatientCase,
        result: Union[DRGResult, ErrorResult, Dict[str, Any]],
        confidence: Optional[GroupConfidence] = None,
        title: str = "DRG 分组结果报告",
        output_filename: Optional[str] = None
    ) -> str:
        """
        生成单个案例的 HTML 报告

        Args:
            case: 患者案例
            result: 分组结果（DRGResult、ErrorResult 或字典）
            confidence: 置信度信息
            title: 报告标题
            output_filename: 输出文件名
            confidence: 置信度信息
            title: 报告标题

        Returns:
            生成的 HTML 文件路径
        """
        # 转换为标准格式
        if isinstance(result, dict):
            if result.get("success", True):
                result = DRGResult.from_dict(result.get("drg_result", {}))
            else:
                result = ErrorResult(
                    error_code=result.get("error_code", "Unknown"),
                    error_message=result.get("error_message", "未知错误"),
                    case_id=case.id
                )

        # 提取结果信息
        if isinstance(result, DRGResult):
            mdc_code = result.mdc_code
            mdc_name = result.mdc_name
            drg_code = result.drg_code
            drg_name = result.drg_name
            adrg_code = result.adrg_code
            adrg_name = result.adrg_name
            grouping_basis = result.grouping_basis
            alternative_groups = result.alternative_groups
        else:
            mdc_code = mdc_name = drg_code = drg_name = adrg_code = adrg_name = grouping_basis = "N/A"
            alternative_groups = []

        # 置信度
        conf_value = confidence.confidence if confidence else None
        conf_model = confidence.model_used if confidence else "-"
        conf_explanation = confidence.explanation if confidence else ""

        # 备选分组 HTML
        if alternative_groups:
            alt_rows = []
            for alt in alternative_groups:
                alt_code = alt.get("drg_code", "-")
                alt_name = alt.get("drg_name", "-")
                alt_reason = alt.get("reason", "-")
                alt_rows.append(f"""
                    <tr>
                        <td><code>{alt_code}</code></td>
                        <td>{alt_name}</td>
                        <td>{alt_reason}</td>
                    </tr>
                """)
            alternative_table_html = f"""
                <table class="alt-table">
                    <thead>
                        <tr><th>DRG代码</th><th>DRG名称</th><th>差异原因</th></tr>
                    </thead>
                    <tbody>
                        {"".join(alt_rows)}
                    </tbody>
                </table>
            """
        else:
            alternative_table_html = "<p class='no-alternatives'>无备选分组</p>"

        # 患者诊断
        diag_rows = []
        for diag in case.diagnoses:
            marker = " [主诊断]" if diag.is_main else ""
            diag_rows.append(f"""
                <tr>
                    <td><code>{diag.code}</code></td>
                    <td>{diag.name}</td>
                    <td>{"是" if diag.is_main else "否"}</td>
                </tr>
            """)
        diag_rows_html = "".join(diag_rows) if diag_rows else "<tr><td colspan='3'>无诊断</td></tr>"

        # 患者手术
        if case.procedures:
            proc_rows = []
            for proc in case.procedures:
                proc_rows.append(f"""
                    <tr>
                        <td><code>{proc.code}</code></td>
                        <td>{proc.name}</td>
                        <td>{proc.timing}</td>
                    </tr>
                """)
            proc_rows_html = "".join(proc_rows)
            proc_section = f"""
        <h2>手术/操作信息</h2>
        <table>
            <thead>
                <tr><th>编码</th><th>名称</th><th>时机</th></tr>
            </thead>
            <tbody>
                {proc_rows_html}
            </tbody>
        </table>
            """
        else:
            proc_section = ""

        # 人口学信息
        if case.demographics:
            demo = case.demographics
            demo_items = []
            demo_items.append(f"<li>年龄: {demo.age}岁</li>")
            demo_items.append(f"<li>性别: {demo.gender}</li>")
            if demo.weight:
                demo_items.append(f"<li>体重: {demo.weight}kg</li>")
            if demo.admission_type:
                demo_items.append(f"<li>入院类型: {demo.admission_type}</li>")
            demo_html = "<ul class='info-list'>" + "".join(demo_items) + "</ul>"
            demo_section = f"<p>无人口统计学信息</p>"
        else:
            demo_html = ""
            demo_section = "<p>无人口统计学信息</p>"

        # 医院信息
        hospital_html = ""
        if case.hospital_name:
            hospital_html = f"<p><strong>医院:</strong> {case.hospital_name}</p>"

        # 置信度条
        if conf_value is not None:
            conf_pct = f"{conf_value * 100:.1f}%"
            features_items = []
            if confidence and confidence.features:
                for k, v in confidence.features.items():
                    features_items.append(f"<p>关键特征: {k} = {v}</p>")
            features_html = "".join(features_items)
            explanation_html = f"<p class='explanation'>{conf_explanation}</p>" if conf_explanation else ""
            confidence_bar = f"""
                <div class="confidence-section">
                    <h4>置信度评估</h4>
                    <div class="confidence-bar">
                        <div class="confidence-fill" style="width: {conf_pct}"></div>
                    </div>
                    <p>置信度: <strong>{conf_pct}</strong></p>
                    <p>评估方法: {conf_model}</p>
                    {features_html}
                    {explanation_html}
                </div>
            """
        else:
            confidence_bar = ""

        # 分组依据文本
        if not grouping_basis:
            grouping_basis = "根据主要诊断和手术操作匹配 DRG 分组规则"

        # 组装 HTML
        html_content = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{title}</title>
    <style>
        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
            line-height: 1.6;
            color: #333;
            background: #f5f5f5;
            padding: 20px;
        }}
        .container {{
            max-width: 1200px;
            margin: 0 auto;
            background: white;
            padding: 30px;
            border-radius: 8px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }}
        h1 {{
            color: #2c3e50;
            border-bottom: 3px solid #3498db;
            padding-bottom: 10px;
            margin-bottom: 20px;
        }}
        h2 {{
            color: #34495e;
            margin-top: 30px;
            margin-bottom: 15px;
        }}
        h3 {{
            color: #555;
            margin: 20px 0 10px;
        }}
        h4 {{
            color: #666;
            margin: 15px 0 10px;
            border-left: 3px solid #3498db;
            padding-left: 10px;
        }}
        .header-info {{
            background: #ecf0f1;
            padding: 15px;
            border-radius: 5px;
            margin-bottom: 20px;
        }}
        .header-info p {{
            margin: 5px 0;
            color: #7f8c8d;
        }}
        .result-box {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 20px;
            border-radius: 8px;
            margin: 15px 0;
        }}
        .result-item {{
            margin: 10px 0;
            display: flex;
            align-items: center;
        }}
        .result-item .label {{
            font-weight: bold;
            width: 80px;
        }}
        .result-item .value {{
            flex: 1;
        }}
        code {{
            background: #f4f4f4;
            padding: 2px 6px;
            border-radius: 3px;
            font-family: "Consolas", "Monaco", monospace;
            color: #e74c3c;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 15px 0;
        }}
        th, td {{
            border: 1px solid #ddd;
            padding: 12px;
            text-align: left;
        }}
        th {{
            background: #3498db;
            color: white;
            font-weight: 600;
        }}
        tr:nth-child(even) {{
            background: #f9f9f9;
        }}
        tr:hover {{
            background: #f1f1f1;
        }}
        .summary-table {{
            margin: 20px 0;
        }}
        .status-success {{
            color: #27ae60;
            font-weight: bold;
        }}
        .status-error {{
            color: #e74c3c;
            font-weight: bold;
        }}
        .error {{
            color: #e74c3c;
            background: #fdf2f2;
            padding: 15px;
            border-radius: 5px;
            border-left: 4px solid #e74c3c;
        }}
        .confidence-section {{
            background: #f8f9fa;
            padding: 15px;
            border-radius: 5px;
            margin-top: 20px;
        }}
        .confidence-bar {{
            height: 20px;
            background: #ecf0f1;
            border-radius: 10px;
            overflow: hidden;
            margin: 10px 0;
        }}
        .confidence-fill {{
            height: 100%;
            background: linear-gradient(90deg, #3498db, #2ecc71);
            border-radius: 10px;
            transition: width 0.3s ease;
        }}
        .alt-table, .comparison-table {{
            font-size: 0.9em;
        }}
        .alternative-comparison {{
            margin-top: 20px;
        }}
        .info-list, .diagnosis-list, .procedure-list {{
            list-style: none;
            padding-left: 0;
        }}
        .info-list li, .diagnosis-list li, .procedure-list li {{
            padding: 8px 12px;
            background: #f9f9f9;
            margin: 5px 0;
            border-radius: 4px;
            border-left: 3px solid #3498db;
        }}
        .no-alternatives, .no-data {{
            color: #7f8c8d;
            font-style: italic;
            padding: 20px;
            text-align: center;
        }}
        .basis-text {{
            background: #f9f9f9;
            padding: 15px;
            border-radius: 5px;
            border-left: 4px solid #3498db;
        }}
        .footer {{
            margin-top: 40px;
            padding-top: 20px;
            border-top: 1px solid #eee;
            color: #7f8c8d;
            text-align: center;
            font-size: 0.9em;
        }}
        .explanation {{
            background: #fff9e6;
            padding: 10px;
            border-radius: 4px;
            margin-top: 10px;
            border-left: 3px solid #f39c12;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>{title}</h1>

        <div class="header-info">
            <p><strong>案例ID:</strong> {case.id}</p>
            <p><strong>生成时间:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
            {hospital_html}
        </div>

        <h2>患者基本信息</h2>
        {demo_html if demo_html else demo_section}

        <h2>诊断信息</h2>
        <table>
            <thead>
                <tr><th>编码</th><th>名称</th><th>主诊断</th></tr>
            </thead>
            <tbody>
                {diag_rows_html}
            </tbody>
        </table>

        {proc_section}

        <h2>分组结果</h2>
        <div class="result-box">
            <div class="result-item">
                <span class="label">MDC:</span>
                <span class="value"><code>{mdc_code}</code> {mdc_name}</span>
            </div>
            <div class="result-item">
                <span class="label">ADRG:</span>
                <span class="value"><code>{adrg_code}</code> {adrg_name}</span>
            </div>
            <div class="result-item">
                <span class="label">DRG:</span>
                <span class="value"><code>{drg_code}</code> {drg_name}</span>
            </div>
        </div>

        <h3>分组依据</h3>
        <p class="basis-text">{grouping_basis}</p>

        {confidence_bar}

        <h3>备选分组</h3>
        {alternative_table_html}

        <div class="footer">
            <p>DRG 分组辅助决策系统 | 报告生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
        </div>
    </div>
</body>
</html>"""

        # 保存文件
        if output_filename is None:
            output_filename = f"drg_report_{case.id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html"

        output_path = self.output_dir / output_filename
        output_path.write_text(html_content, encoding="utf-8")

        return str(output_path)


def create_report_generator(
    template_dir: Optional[str] = None,
    output_dir: str = "reports"
) -> HTMLReportGenerator:
    """
    创建报告生成器的便捷函数

    Args:
        template_dir: 模板目录路径
        output_dir: 输出目录路径

    Returns:
        HTMLReportGenerator 实例
    """
    return HTMLReportGenerator(template_dir=template_dir, output_dir=output_dir)