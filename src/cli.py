"""
DRG 分组辅助决策系统 - CLI 命令行界面

基于 click 实现的命令行工具，支持：
- 加载患者数据（CSV/Excel）
- 执行 DRG 分组
- 输出分组结果（终端/文件）
"""

import sys
from pathlib import Path
from typing import Optional, List, Dict, Any
import json

import click
from rich.console import Console
from rich.table import Table, box
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn
from rich.panel import Panel
from rich.syntax import Syntax
from rich.tree import Tree

from src.models import PatientCase, DRGResult, ErrorResult, GroupConfidence
from src.drg_grouper import DRGGrouper
from src.mdc_classifier import MDCClassifier
from src.adrg_engine import ADRGEngine
from src.data_loader import load_patient_cases, DataLoadError
from src.ml_predictor import DRGMLPredictor
from src.exporters import export_results, CSVExporter, JSONExporter, ExcelExporter

console = Console()


class CLIContext:
    """CLI 上下文对象，用于在命令之间传递数据"""

    def __init__(self):
        self.grouper: Optional[DRGGrouper] = None
        self.patient_cases: List[PatientCase] = []
        self.results: List[DRGResult | ErrorResult] = []
        self.verbose: bool = False
        self.ml_predictor: Optional["DRGMLPredictor"] = None
        self.model_path: Optional[str] = None


pass_context = click.make_pass_decorator(CLIContext, ensure=True)


def print_banner():
    """打印欢迎横幅"""
    banner = """
╔══════════════════════════════════════════════════════════════════╗
║                                                                  ║
║     ██████╗  ██████╗  ██████╗ ████████╗ ██████╗  ██████╗ ██╗    ║
║     ██╔══██╗██╔════╝ ██╔═══██╗╚══██╔══╝██╔═══██╗██╔════╝ ██║    ║
║     ██████╔╝██║  ███╗██║   ██║   ██║   ██║   ██║██║  ███╗██║    ║
║     ██╔═══╝ ██║   ██║██║   ██║   ██║   ██║   ██║██║   ██║██║    ║
║     ██║     ╚██████╔╝╚██████╔╝   ██║   ╚██████╔╝╚██████╔╝███████╗║
║     ╚═╝      ╚═════╝  ╚═════╝    ╚═╝    ╚═════╝  ╚═════╝ ╚══════╝║
║                                                                  ║
║         DRG 分组辅助决策系统 - 命令行工具 v1.0                    ║
║                                                                  ║
╚══════════════════════════════════════════════════════════════════╝
    """
    console.print(banner.strip(), style="bold cyan")


def print_success(msg: str):
    """打印成功消息"""
    console.print(f"✅ {msg}", style="bold green")


def print_error(msg: str):
    """打印错误消息"""
    console.print(f"❌ {msg}", style="bold red")


def print_warning(msg: str):
    """打印警告消息"""
    console.print(f"⚠️  {msg}", style="bold yellow")


def print_info(msg: str):
    """打印信息消息"""
    console.print(f"ℹ️  {msg}", style="bold blue")


@click.group()
@click.option("--verbose", "-v", is_flag=True, help="详细输出模式")
@click.version_option(version="1.0.0", prog_name="drg-grouping-advisor")
def cli(verbose: bool):
    """
    DRG 分组辅助决策系统

    支持从 HIS 系统导出的患者数据文件中读取患者诊断和手术信息，
    基于 DRG 分组规则进行智能分组，输出分组结果和置信度评估。
    """
    ctx = CLIContext()
    ctx.verbose = verbose


@cli.command("load")
@click.argument("input_file", type=click.Path(exists=True))
@click.option("--encoding", "-e", default="utf-8", help="CSV 文件编码（默认 utf-8）")
@click.option("--sheet", "-s", default=None, help="Excel 工作表名称")
@pass_context
def load_command(ctx: CLIContext, input_file: str, encoding: str, sheet: Optional[str]):
    """
    加载患者数据文件

    读取 INPUT_FILE（CSV 或 Excel 格式），解析患者诊断和手术数据。
    支持标准 HIS 系统导出格式，自动识别列名。

    示例:
        drg load data/patients.csv
        drg load data/patients.xlsx --sheet "Sheet1"
        drg load data/patients.csv -e gbk
    """
    print_banner()

    file_path = Path(input_file)
    console.print(f"\n[bold]加载数据文件:[/bold] {file_path}")

    try:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            task = progress.add_task("正在解析文件...", total=None)

            kwargs = {}
            if file_path.suffix.lower() == ".csv":
                kwargs["encoding"] = encoding
            elif sheet:
                kwargs["sheet_name"] = sheet

            cases = load_patient_cases(str(file_path), **kwargs)

            progress.update(task, completed=True)

        ctx.patient_cases = cases

        # 显示加载结果
        console.print()
        result_panel = Panel(
            f"[bold green]成功加载 {len(cases)} 条患者记录[/bold green]\n\n"
            f"文件: {file_path.name}\n"
            f"格式: {file_path.suffix.upper()}",
            title="加载完成",
            box=box.ROUNDED
        )
        console.print(result_panel)

        # 显示数据概览
        if ctx.verbose and cases:
            _show_data_overview(cases)

    except DataLoadError as e:
        print_error(f"数据加载失败: {e}")
        sys.exit(1)
    except Exception as e:
        print_error(f"未知错误: {e}")
        if ctx.verbose:
            import traceback
            console.print(traceback.format_exc())
        sys.exit(1)


@cli.command("group")
@click.option("--input", "-i", "input_file", type=click.Path(exists=True), help="患者数据文件路径")
@click.option("--output", "-o", "output_file", type=click.Path(), help="输出文件路径")
@click.option("--rules", "-r", "rules_dir", type=click.Path(exists=True), default="rules", help="规则文件目录")
@click.option("--format", "-f", "output_format", type=click.Choice(["table", "json", "csv", "excel"]), default="table", help="输出格式")
@click.option("--export", "-e", "export_format", type=click.Choice(["csv", "json", "excel"]), default=None, help="导出分组结果为指定格式文件")
@click.option("--export-dir", "-d", "export_dir", type=click.Path(), default="exports", help="导出文件目录")
@pass_context
def group_command(ctx: CLIContext, input_file: Optional[str], output_file: Optional[str], rules_dir: str, output_format: str, export_format: Optional[str], export_dir: str):
    """
    执行 DRG 分组

    对加载的患者数据进行 DRG 分组，输出分组结果。
    可以直接指定输入文件（无需先 load），也可以使用已加载的数据。

    示例:
        drg group -i data/patients.csv
        drg group -i data/patients.csv -o results.json -f json
        drg group --format table
    """
    print_banner()

    # 如果没有预加载数据，尝试从输入文件加载
    if not ctx.patient_cases:
        if not input_file:
            print_error("请先使用 'load' 命令加载数据，或通过 --input 指定数据文件")
            sys.exit(1)

        file_path = Path(input_file)
        console.print(f"\n[bold]加载数据文件:[/bold] {file_path}")

        try:
            cases = load_patient_cases(str(file_path))
            ctx.patient_cases = cases
            print_success(f"成功加载 {len(cases)} 条患者记录")
        except DataLoadError as e:
            print_error(f"数据加载失败: {e}")
            sys.exit(1)

    if not ctx.patient_cases:
        print_error("没有可分组的患者数据")
        sys.exit(1)

    # 创建分组器
    console.print(f"\n[bold]初始化分组器...[/bold]")
    try:
        rules_path = Path(rules_dir)
        # 直接创建分组器组件，避免 create_drg_grouper 中的路径类型问题
        mdc_classifier = MDCClassifier()
        adrg_engine = ADRGEngine(rules_path if rules_path.exists() else None)
        if rules_path.exists():
            adrg_engine.load_rules()
        grouper = DRGGrouper(mdc_classifier=mdc_classifier, adrg_engine=adrg_engine)
        ctx.grouper = grouper
        print_success("分组器初始化完成")
    except Exception as e:
        print_error(f"分组器初始化失败: {e}")
        if ctx.verbose:
            import traceback
            console.print(traceback.format_exc())
        sys.exit(1)

    # 执行分组
    console.print(f"\n[bold]正在执行 DRG 分组...[/bold]")

    results = []
    case_ids = []  # 跟踪每个结果对应的患者ID
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    ) as progress:
        task = progress.add_task(f"分组中...", total=len(ctx.patient_cases))

        for case in ctx.patient_cases:
            result = grouper.group(case)
            results.append(result)
            case_ids.append(case.id)
            progress.advance(task)

    # 将 case_id 注入到结果中（用于显示）
    ctx.results = []
    for case_id, result in zip(case_ids, results):
        if isinstance(result, DRGResult):
            # 创建带 case_id 的结果副本
            result_with_id = DRGResult(
                drg_code=result.drg_code,
                drg_name=result.drg_name,
                mdc_code=result.mdc_code,
                mdc_name=result.mdc_name,
                adrg_code=result.adrg_code,
                adrg_name=result.adrg_name,
                grouping_basis=result.grouping_basis,
                alternative_groups=result.alternative_groups
            )
            result_with_id.case_id = case_id
            ctx.results.append(result_with_id)
        else:
            result.case_id = case_id
            ctx.results.append(result)

    # 统计结果
    success_count = sum(1 for r in results if isinstance(r, DRGResult))
    error_count = sum(1 for r in results if isinstance(r, ErrorResult))

    # 显示结果摘要
    console.print()
    summary_panel = Panel(
        f"[bold]总记录数:[/bold] {len(results)}\n"
        f"[bold green]成功分组:[/bold green] {success_count}\n"
        f"[bold red]分组失败:[/bold red] {error_count}",
        title="分组结果摘要",
        box=box.ROUNDED
    )
    console.print(summary_panel)

    # 输出结果
    if output_file:
        _write_output(ctx, output_file, output_format)
    else:
        _print_results(ctx, output_format)

    # 导出分组结果
    if export_format:
        console.print(f"\n[bold]导出分组结果...[/bold]")
        try:
            # 将结果转换为字典格式
            results_dict = []
            for result in ctx.results:
                if isinstance(result, DRGResult):
                    results_dict.append({
                        "case_id": result.case_id if hasattr(result, 'case_id') else "-",
                        "status": "success",
                        "drg_code": result.drg_code,
                        "drg_name": result.drg_name,
                        "mdc_code": result.mdc_code,
                        "mdc_name": result.mdc_name,
                        "adrg_code": result.adrg_code,
                        "adrg_name": result.adrg_name,
                        "grouping_basis": result.grouping_basis,
                        "alternative_groups": result.alternative_groups,
                        "confidence": 0.0,
                        "confidence_level": "中"
                    })
                else:
                    results_dict.append({
                        "case_id": result.case_id if hasattr(result, 'case_id') else "-",
                        "status": "error",
                        "error_code": result.error_code,
                        "error_message": result.error_message,
                        "suggestion": result.suggestion
                    })

            export_path = export_results(
                ctx.patient_cases,
                results_dict,
                format=export_format,
                output_dir=export_dir
            )
            print_success(f"分组结果已导出到: {export_path}")
        except Exception as e:
            print_error(f"导出失败: {e}")
            if ctx.verbose:
                import traceback
                console.print(traceback.format_exc())


@cli.command("info")
def info_command():
    """
    显示系统信息

    展示 DRG 分组系统的版本、配置和规则状态。
    """
    print_banner()

    console.print("\n[bold]系统信息[/bold]\n")

    info_table = Table(box=box.ROUNDED)
    info_table.add_column("项目", style="cyan")
    info_table.add_column("值", style="green")

    info_table.add_row("版本", "1.0.0")
    info_table.add_row("Python", sys.version.split()[0])

    # 检查规则文件
    rules_dir = Path("rules")
    if rules_dir.exists():
        rule_files = list(rules_dir.glob("*.yaml")) + list(rules_dir.glob("*.json"))
        info_table.add_row("规则目录", str(rules_dir))
        info_table.add_row("规则文件数", str(len(rule_files)))
    else:
        info_table.add_row("规则目录", "未找到 (使用内置规则)")

    console.print(info_table)

    # 显示支持的 MDC
    from src.mdc_classifier import MDCClassifier
    mdc_classifier = MDCClassifier()
    mdc_codes = mdc_classifier.get_all_mdc_codes()

    console.print(f"\n[bold]支持的 MDC 主诊断大类:[/bold] {len(mdc_codes)} 个")
    mdc_tree = Tree("[bold]MDC 分类[/bold]")
    for code in sorted(mdc_codes)[:10]:
        mdc_info = mdc_classifier.get_mdc_info(code)
        mdc_tree.add(f"{code}: {mdc_info['mdc_name'] if mdc_info else '未知'}")

    if len(mdc_codes) > 10:
        mdc_tree.add(f"... 还有 {len(mdc_codes) - 10} 个 MDC 组")

    console.print(mdc_tree)


@cli.command("validate")
@click.argument("input_file", type=click.Path(exists=True))
@click.option("--encoding", "-e", default="utf-8", help="CSV 文件编码")
@pass_context
def validate_command(ctx: CLIContext, input_file: str, encoding: str):
    """
    验证数据文件格式

    检查 INPUT_FILE 的列结构和数据完整性，输出验证报告。

    示例:
        drg validate data/patients.csv
        drg validate data/patients.csv -e gbk
    """
    print_banner()

    file_path = Path(input_file)
    console.print(f"\n[bold]验证数据文件:[/bold] {file_path}\n")

    try:
        from src.data_loader import CSVReader, ExcelReader, ColumnMapping

        if file_path.suffix.lower() == ".csv":
            reader = CSVReader(str(file_path), encoding=encoding)
        else:
            reader = ExcelReader(str(file_path))

        headers, rows = [], []
        if isinstance(reader, CSVReader):
            headers, rows = reader._read_csv()
        else:
            # Excel reader uses different approach
            import pandas as pd
            df = pd.read_excel(file_path)
            headers = df.columns.tolist()
            rows = df.to_dict('records')

        mapping = reader._auto_detect_columns(headers)

        # 验证结果表
        validation_table = Table(title="列映射验证", box=box.ROUNDED)
        validation_table.add_column("字段", style="cyan")
        validation_table.add_column("状态", style="bold")
        validation_table.add_column("映射列名", style="green")

        field_status = [
            ("患者ID", mapping["patient_id"]),
            ("主要诊断编码", mapping["main_diag_code"]),
            ("主要诊断名称", mapping["main_diag_name"]),
            ("年龄", mapping["age"]),
            ("性别", mapping["gender"]),
        ]

        for field_name, col_name in field_status:
            if col_name:
                validation_table.add_row(field_name, "✅ 已识别", col_name)
            else:
                validation_table.add_row(field_name, "⚠️ 未找到", "-")

        console.print(validation_table)

        console.print(f"\n[bold]数据记录数:[/bold] {len(rows)}")

        # 显示前几行数据预览
        if rows:
            console.print(f"\n[bold]数据预览 (前3条):[/bold]")
            preview_table = Table(box=box.SIMPLE)
            preview_table.add_column("患者ID", style="cyan")
            preview_table.add_column("主要诊断", style="green")
            preview_table.add_column("年龄", style="yellow")
            preview_table.add_column("性别", style="magenta")

            for row in rows[:3]:
                pid = row.get(mapping["patient_id"], "N/A") if isinstance(row, dict) else "N/A"
                diag = row.get(mapping["main_diag_code"], "N/A") if isinstance(row, dict) else "N/A"
                age = str(row.get(mapping["age"], "N/A")) if isinstance(row, dict) else "N/A"
                gender = row.get(mapping["gender"], "N/A") if isinstance(row, dict) else "N/A"
                preview_table.add_row(str(pid)[:20], str(diag)[:30], str(age), str(gender))

            console.print(preview_table)

    except Exception as e:
        print_error(f"验证失败: {e}")
        sys.exit(1)


@cli.command("export")
@click.option("--input", "-i", "input_file", type=click.Path(exists=True), help="要导出的数据文件路径（CSV/Excel/JSON）")
@click.option("--format", "-f", "export_format", type=click.Choice(["csv", "json", "excel"]), required=True, help="导出格式")
@click.option("--output", "-o", "output_file", type=click.Path(), help="输出文件路径（可选，默认自动生成）")
@click.option("--export-dir", "-d", "export_dir", type=click.Path(), default="exports", help="导出文件目录")
@click.option("--encoding", "-e", default="utf-8", help="CSV 文件编码")
@click.option("--type", "-t", "data_type", type=click.Choice(["cases", "results"]), default="results", help="数据类型")
@pass_context
def export_command(ctx: CLIContext, input_file: Optional[str], export_format: str, output_file: Optional[str], export_dir: str, encoding: str, data_type: str):
    """
    导出 DRG 分组结果

    支持导出为 CSV、JSON、Excel 格式。

    示例:
        drg export -i results.json -f csv
        drg export -i data/patients.csv -f excel -d exports
        drg export --input results.json --format json --output my_export.json
    """
    print_banner()

    console.print(f"\n[bold]导出格式:[/bold] {export_format.upper()}")
    console.print(f"[bold]导出目录:[/bold] {export_dir}")

    try:
        # 读取输入数据
        if input_file:
            file_path = Path(input_file)
            console.print(f"\n[bold]读取数据文件:[/bold] {file_path}")

            if file_path.suffix.lower() == ".json":
                # 读取 JSON 文件
                with open(file_path, "r", encoding="utf-8") as f:
                    data = json.load(f)

                # 解析数据
                if "results" in data:
                    # 格式: {results: [...], ...}
                    cases = []
                    results = data.get("results", [])

                    # 尝试从 results 中提取 cases
                    for r in results:
                        if "case" in r:
                            case_data = r["case"]
                            if isinstance(case_data, dict):
                                from src.models import PatientCase
                                case = PatientCase.from_dict(case_data)
                                cases.append(case)

                elif isinstance(data, list):
                    # 格式: [...]
                    results = data
                    cases = []
                else:
                    print_error("无法识别的 JSON 格式")
                    sys.exit(1)

            elif file_path.suffix.lower() in (".csv", ".xlsx", ".xls"):
                # 读取 CSV/Excel 文件
                cases = load_patient_cases(str(file_path), encoding=encoding if file_path.suffix.lower() == ".csv" else None)
                results = ctx.results if ctx.results else []

                if not cases and not results:
                    print_warning("未找到可导出的数据，请先运行 'group' 命令或提供包含分组结果的 JSON 文件")
                    sys.exit(1)
            else:
                print_error(f"不支持的文件格式: {file_path.suffix}")
                sys.exit(1)

        elif ctx.patient_cases and ctx.results:
            # 使用内存中的数据
            cases = ctx.patient_cases
            results = ctx.results

            # 将 results 转换为字典格式
            results_dict = []
            for result in results:
                if isinstance(result, DRGResult):
                    results_dict.append({
                        "case_id": result.case_id if hasattr(result, 'case_id') else "-",
                        "status": "success",
                        "drg_code": result.drg_code,
                        "drg_name": result.drg_name,
                        "mdc_code": result.mdc_code,
                        "mdc_name": result.mdc_name,
                        "adrg_code": result.adrg_code,
                        "adrg_name": result.adrg_name,
                        "grouping_basis": result.grouping_basis,
                        "alternative_groups": result.alternative_groups,
                        "confidence": 0.0,
                        "confidence_level": "中"
                    })
                else:
                    results_dict.append({
                        "case_id": result.case_id if hasattr(result, 'case_id') else "-",
                        "status": "error",
                        "error_code": result.error_code,
                        "error_message": result.error_message,
                        "suggestion": result.suggestion
                    })
            results = results_dict

        else:
            print_error("没有可导出的数据，请先运行 'group' 命令或通过 --input 指定数据文件")
            sys.exit(1)

        console.print(f"[bold]待导出记录数:[/bold] {len(results)}")

        # 执行导出
        console.print(f"\n[bold]正在导出...[/bold]")
        export_path = export_results(
            cases,
            results,
            format=export_format,
            output_filename=output_file,
            output_dir=export_dir
        )

        print_success(f"导出完成: {export_path}")

    except FileNotFoundError:
        print_error(f"文件不存在: {input_file}")
        sys.exit(1)
    except Exception as e:
        print_error(f"导出失败: {e}")
        if ctx.verbose:
            import traceback
            console.print(traceback.format_exc())
        sys.exit(1)


@cli.command("train")
@click.option("--input", "-i", "input_file", type=click.Path(exists=True), required=True, help="训练数据文件路径（CSV/Excel）")
@click.option("--drg-column", "-d", "drg_column", default="drg_code", help="DRG 分组标签列名")
@click.option("--model-type", "-m", "model_type", type=click.Choice(["decision_tree", "xgboost"]), default="decision_tree", help="模型类型")
@click.option("--output", "-o", "output_file", type=click.Path(), default="models/drg_model.joblib", help="模型输出路径")
@click.option("--max-depth", type=int, default=10, help="决策树最大深度")
@click.option("--cv", type=int, default=5, help="交叉验证折数")
@click.option("--encoding", "-e", default="utf-8", help="CSV 文件编码")
@pass_context
def train_command(ctx: CLIContext, input_file: str, drg_column: str, model_type: str, output_file: str, max_depth: int, cv: int, encoding: str):
    """
    训练 DRG 分组 ML 模型

    使用历史已分组的患者数据训练机器学习模型，预测 DRG 分组。
    模型可作为规则引擎的补充，提供置信度评估。

    示例:
        drg train -i data/patients_labeled.csv -d drg_code -o models/drg_model.joblib
        drg train -i data/patients_labeled.xlsx --model-type xgboost --max-depth 15
    """
    print_banner()

    file_path = Path(input_file)
    console.print(f"\n[bold]训练数据文件:[/bold] {file_path}")
    console.print(f"[bold]模型类型:[/bold] {model_type}")
    console.print(f"[bold]DRG 标签列:[/bold] {drg_column}")

    try:
        import pandas as pd
        from src.data_loader import CSVReader, ExcelReader

        # 加载训练数据
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            task = progress.add_task("加载训练数据...", total=None)

            if file_path.suffix.lower() == ".csv":
                reader = CSVReader(str(file_path), encoding=encoding)
                headers, rows = reader._read_csv()
            else:
                df = pd.read_excel(file_path)
                headers = df.columns.tolist()
                rows = df.to_dict("records")

            mapping = reader._auto_detect_columns(headers) if hasattr(reader, "_auto_detect_columns") else {}

            # 使用 data_loader 加载患者案例
            cases = load_patient_cases(str(file_path), encoding=encoding if file_path.suffix.lower() == ".csv" else None)

            # 读取 DRG 标签
            if file_path.suffix.lower() == ".csv":
                labels_df = pd.read_csv(file_path, encoding=encoding)
            else:
                labels_df = pd.read_excel(file_path)

            if drg_column not in labels_df.columns:
                print_error(f"未找到 DRG 列 '{drg_column}'，可用列: {', '.join(labels_df.columns)}")
                sys.exit(1)

            drg_labels = labels_df[drg_column].tolist()

            progress.update(task, completed=True)

        # 验证数据量
        if len(cases) < 10:
            print_error(f"训练数据不足：需要至少 10 条记录，当前只有 {len(cases)} 条")
            sys.exit(1)

        if len(cases) != len(drg_labels):
            print_error(f"数据长度不匹配：患者记录 {len(cases)} 条，DRG 标签 {len(drg_labels)} 条")
            sys.exit(1)

        console.print(f"\n[bold green]✓[/bold green] 加载了 {len(cases)} 条训练记录")

        # 创建模型输出目录
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # 创建并训练模型
        console.print(f"\n[bold]开始训练模型...[/bold]")
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            task = progress.add_task("训练中...", total=None)

            predictor = DRGMLPredictor(model_type=model_type)
            result = predictor.train(
                cases,
                drg_labels,
                max_depth=max_depth,
                min_samples_split=5,
                min_samples_leaf=2
            )

            # 交叉验证
            if cv > 1:
                cv_result = predictor.cross_validate(cases, drg_labels, cv=cv)

            progress.update(task, completed=True)

        # 保存模型
        predictor.save_model(str(output_path))
        print_success(f"模型已保存到: {output_path}")

        # 显示训练结果
        console.print()
        result_panel = Panel(
            f"[bold]模型类型:[/bold] {result['model_type']}\n"
            f"[bold]训练样本数:[/bold] {result['n_samples']}\n"
            f"[bold]特征数量:[/bold] {result['n_features']}\n"
            f"[bold]DRG 类别数:[/bold] {result['n_classes']}\n"
            f"[bold]训练准确率:[/bold] {result['train_accuracy']:.2%}\n"
            + (f"[bold]交叉验证准确率:[/bold] {cv_result['mean_accuracy']:.2%} (±{cv_result['std_accuracy']:.2%})\n" if cv > 1 else ""),
            title="训练结果",
            box=box.ROUNDED
        )
        console.print(result_panel)

        # 显示 DRG 类别分布
        console.print(f"\n[bold]DRG 类别分布 (前10个):[/bold]")
        drg_counts: Dict[str, int] = {}
        for label in drg_labels:
            drg_counts[label] = drg_counts.get(label, 0) + 1
        top_drg = sorted(drg_counts.items(), key=lambda x: x[1], reverse=True)[:10]

        drg_table = Table(box=box.ROUNDED)
        drg_table.add_column("DRG 代码", style="cyan")
        drg_table.add_column("数量", style="yellow", justify="right")
        drg_table.add_column("占比", style="green", justify="right")
        for drg_code, count in top_drg:
            pct = count / len(drg_labels) * 100
            drg_table.add_row(drg_code, str(count), f"{pct:.1f}%")
        console.print(drg_table)

        # 保存训练信息
        ctx.ml_predictor = predictor
        ctx.model_path = str(output_path)

        print_success("模型训练完成！")

    except Exception as e:
        print_error(f"训练失败: {e}")
        if ctx.verbose:
            import traceback
            console.print(traceback.format_exc())
        sys.exit(1)


@cli.command("predict")
@click.option("--input", "-i", "input_file", type=click.Path(exists=True), required=True, help="患者数据文件路径（CSV/Excel）")
@click.option("--model", "-m", "model_path", type=click.Path(exists=True), default="models/drg_model.joblib", help="模型文件路径")
@click.option("--output", "-o", "output_file", type=click.Path(), help="输出文件路径")
@click.option("--format", "-f", "output_format", type=click.Choice(["table", "json", "csv"]), default="table", help="输出格式")
@click.option("--encoding", "-e", default="utf-8", help="CSV 文件编码")
@pass_context
def predict_command(ctx: CLIContext, input_file: str, model_path: str, output_file: Optional[str], output_format: str, encoding: str):
    """
    使用 ML 模型预测 DRG 分组

    使用训练好的 ML 模型对患者数据进行 DRG 分组预测。
    需要先使用 train 命令训练模型。

    示例:
        drg predict -i data/patients.csv -m models/drg_model.joblib
        drg predict -i data/patients.csv -o results.json -f json
    """
    print_banner()

    file_path = Path(input_file)
    model_file = Path(model_path)

    console.print(f"\n[bold]患者数据文件:[/bold] {file_path}")
    console.print(f"[bold]模型文件:[/bold] {model_file}")

    try:
        # 加载模型
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            task = progress.add_task("加载模型...", total=None)

            predictor = DRGMLPredictor()
            predictor.load_model(str(model_file))

            progress.update(task, completed=True)

        print_success("模型加载成功")

        # 加载患者数据
        console.print(f"\n[bold]加载患者数据...[/bold]")
        cases = load_patient_cases(str(file_path), encoding=encoding if file_path.suffix.lower() == ".csv" else None)

        if not cases:
            print_error("未找到患者数据")
            sys.exit(1)

        console.print(f"[bold green]✓[/bold green] 加载了 {len(cases)} 条患者记录")

        # 执行预测
        console.print(f"\n[bold]正在预测...[/bold]")

        predictions = []
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            console=console,
        ) as progress:
            task = progress.add_task(f"预测中...", total=len(cases))

            for case in cases:
                drg_code, confidence = predictor.predict(case)
                conf_val = float(confidence.confidence)
                predictions.append({
                    "case_id": case.id,
                    "drg_code": drg_code,
                    "confidence": conf_val,
                    "confidence_level": _get_confidence_level(conf_val),
                    "explanation": confidence.explanation,
                    "top_predictions": confidence.features.get("top_predictions", []) if confidence.features else []
                })
                progress.advance(task)

        # 统计结果
        total = len(predictions)
        high_conf = sum(1 for p in predictions if p["confidence_level"] == "高")
        medium_conf = sum(1 for p in predictions if p["confidence_level"] in ("较高", "中"))
        low_conf = sum(1 for p in predictions if p["confidence_level"] == "低")
        avg_conf = float(sum(p["confidence"] for p in predictions) / total) if total > 0 else 0.0

        console.print()
        summary_panel = Panel(
            f"[bold]总记录数:[/bold] {total}\n"
            f"[bold green]高置信度:[/bold green] {high_conf} ({high_conf/total*100:.1f}%)\n"
            f"[bold yellow]中置信度:[/bold yellow] {medium_conf} ({medium_conf/total*100:.1f}%)\n"
            f"[bold red]低置信度:[/bold red] {low_conf} ({low_conf/total*100:.1f}%)\n"
            f"[bold]平均置信度:[/bold] {avg_conf:.1%}",
            title="预测结果摘要",
            box=box.ROUNDED
        )
        console.print(summary_panel)

        # 输出结果
        if output_file:
            _write_predictions_output(predictions, output_file, output_format)
        else:
            _print_predictions(predictions, output_format)

        ctx.ml_predictor = predictor
        print_success("预测完成！")

    except FileNotFoundError:
        print_error(f"模型文件不存在: {model_file}，请先使用 train 命令训练模型")
        sys.exit(1)
    except Exception as e:
        print_error(f"预测失败: {e}")
        if ctx.verbose:
            import traceback
            console.print(traceback.format_exc())
        sys.exit(1)


def _get_confidence_level(confidence: float) -> str:
    """根据置信度值返回置信度等级"""
    if confidence >= 0.85:
        return "高"
    elif confidence >= 0.7:
        return "较高"
    elif confidence >= 0.5:
        return "中"
    else:
        return "低"


def _print_predictions(predictions: List[Dict[str, Any]], output_format: str):
    """打印预测结果"""
    if output_format == "json":
        json_str = json.dumps(predictions, ensure_ascii=False, indent=2)
        syntax = Syntax(json_str, "json", theme="monokai", line_numbers=False)
        console.print(syntax)
    else:
        pred_table = Table(
            title="DRG 预测结果",
            box=box.ROUNDED,
            show_lines=True
        )
        pred_table.add_column("患者ID", style="cyan", no_wrap=True)
        pred_table.add_column("预测 DRG", style="bold green", no_wrap=True)
        pred_table.add_column("置信度", style="yellow", no_wrap=True)
        pred_table.add_column("等级", style="bold")

        for pred in predictions:
            conf_pct = f"{pred['confidence']:.1%}"
            conf_level = pred["confidence_level"]
            level_style = "bold green" if conf_level == "高" else "bold yellow" if conf_level in ("较高", "中") else "bold red"
            drg_code = str(pred["drg_code"]) if pred["drg_code"] else "N/A"

            pred_table.add_row(
                pred["case_id"][:15],
                drg_code,
                conf_pct,
                f"[{level_style}]{conf_level}[/{level_style}]"
            )

        console.print(pred_table)


def _write_predictions_output(predictions: List[Dict[str, Any]], output_file: str, output_format: str):
    """将预测结果写入文件"""
    output_path = Path(output_file)

    try:
        if output_format == "json":
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(predictions, f, ensure_ascii=False, indent=2)
        elif output_format == "csv":
            import csv
            with open(output_path, "w", encoding="utf-8", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["患者ID", "预测DRG", "置信度", "置信度等级", "说明"])
                for pred in predictions:
                    writer.writerow([
                        pred["case_id"],
                        pred["drg_code"],
                        f"{pred['confidence']:.4f}",
                        pred["confidence_level"],
                        pred["explanation"]
                    ])
        else:
            print_warning(f"输出格式 {output_format} 暂不支持文件输出")
            _print_predictions(predictions, "table")
            return

        print_success(f"预测结果已保存到: {output_path}")

    except Exception as e:
        print_error(f"写入文件失败: {e}")
        sys.exit(1)


def _show_data_overview(cases: List[PatientCase]):
    """显示数据概览（verbose 模式）"""
    overview_table = Table(title="患者数据概览", box=box.ROUNDED)
    overview_table.add_column("患者ID", style="cyan")
    overview_table.add_column("主要诊断", style="green")
    overview_table.add_column("诊断数", style="yellow", justify="center")
    overview_table.add_column("手术数", style="magenta", justify="center")
    overview_table.add_column("年龄", style="blue")
    overview_table.add_column("性别", style="red")

    for case in cases[:10]:  # 最多显示10条
        main_diag = case.main_diagnosis
        diag_code = main_diag.code if main_diag else "N/A"
        demographics = case.demographics
        age = str(demographics.age) if demographics else "N/A"
        gender = demographics.gender if demographics else "N/A"

        overview_table.add_row(
            case.id[:15],
            diag_code[:30],
            str(len(case.diagnoses)),
            str(len(case.procedures)),
            age,
            gender
        )

    console.print(overview_table)

    if len(cases) > 10:
        console.print(f"\n[dim]... 还有 {len(cases) - 10} 条记录[/dim]")


def _print_results(ctx: CLIContext, output_format: str):
    """在终端打印分组结果"""
    if output_format == "json":
        _print_json_results(ctx.results)
    else:
        _print_table_results(ctx.results, ctx.verbose)


def _print_table_results(results: List[DRGResult | ErrorResult], verbose: bool = False):
    """以表格形式打印结果"""
    result_table = Table(
        title="DRG 分组结果",
        box=box.ROUNDED,
        show_lines=True
    )
    result_table.add_column("患者ID", style="cyan", no_wrap=True)
    result_table.add_column("DRG", style="bold green", no_wrap=True)
    result_table.add_column("DRG名称", style="green")
    result_table.add_column("MDC", style="yellow", no_wrap=True)
    result_table.add_column("状态", style="bold")

    if verbose:
        result_table.add_column("分组依据", style="dim")

    for result in results:
        if isinstance(result, DRGResult):
            result_table.add_row(
                result.case_id if hasattr(result, 'case_id') else "-",
                result.drg_code,
                result.drg_name[:20],
                result.mdc_code,
                "✅ 成功",
            )
            if verbose:
                result_table.add_row(
                    "", "", "", "", "",
                    result.grouping_basis[:50] if result.grouping_basis else "-"
                )
        else:
            result_table.add_row(
                result.case_id if hasattr(result, 'case_id') else "-",
                "❌ 失败",
                result.error_code,
                "-",
                "❌ 失败",
            )
            if verbose:
                result_table.add_row(
                    "", "", "", "", "",
                    result.error_message[:50] if result.error_message else "-"
                )

    console.print(result_table)


def _print_json_results(results: List[DRGResult | ErrorResult]):
    """以 JSON 格式打印结果"""
    output_data = []
    for result in results:
        if isinstance(result, DRGResult):
            output_data.append({
                "status": "success",
                **result.to_dict()
            })
        else:
            output_data.append({
                "status": "error",
                "case_id": result.case_id,
                "error_code": result.error_code,
                "error_message": result.error_message,
                "suggestion": result.suggestion
            })

    json_str = json.dumps(output_data, ensure_ascii=False, indent=2)
    syntax = Syntax(json_str, "json", theme="monokai", line_numbers=False)
    console.print(syntax)


def _write_output(ctx: CLIContext, output_file: str, output_format: str):
    """将结果写入文件"""
    output_path = Path(output_file)

    try:
        if output_format == "json":
            output_data = []
            for result in ctx.results:
                if isinstance(result, DRGResult):
                    output_data.append({"status": "success", **result.to_dict()})
                else:
                    output_data.append({
                        "status": "error",
                        "case_id": result.case_id,
                        "error_code": result.error_code,
                        "error_message": result.error_message
                    })
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(output_data, f, ensure_ascii=False, indent=2)

        elif output_format == "csv":
            import csv
            with open(output_path, "w", encoding="utf-8", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["患者ID", "DRG编码", "DRG名称", "MDC编码", "MDC名称", "ADRG编码", "ADRG名称", "分组依据", "状态"])

                for result in ctx.results:
                    if isinstance(result, DRGResult):
                        writer.writerow([
                            result.case_id if hasattr(result, 'case_id') else "-",
                            result.drg_code,
                            result.drg_name,
                            result.mdc_code,
                            result.mdc_name,
                            result.adrg_code,
                            result.adrg_name,
                            result.grouping_basis,
                            "成功"
                        ])
                    else:
                        writer.writerow([
                            result.case_id if hasattr(result, 'case_id') else "-",
                            "",
                            "",
                            "",
                            "",
                            "",
                            "",
                            result.error_message,
                            f"失败({result.error_code})"
                        ])

        else:
            print_warning(f"输出格式 {output_format} 暂不支持文件输出，默认输出到终端")
            _print_results(ctx, output_format)
            return

        print_success(f"结果已保存到: {output_path}")

    except Exception as e:
        print_error(f"写入文件失败: {e}")
        sys.exit(1)


def main():
    """CLI 入口函数"""
    cli()


if __name__ == "__main__":
    main()