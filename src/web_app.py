"""
DRG 分组辅助决策系统 - Streamlit Web 界面
"""
import streamlit as st
import pandas as pd
import json
from pathlib import Path
import sys
from datetime import datetime

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.models import PatientCase, Diagnosis, Procedure, Demographics, ErrorResult, DRGResult
from src.data_loader import load_patient_cases, CSVReader, ExcelReader
from src.mdc_classifier import MDCClassifier
from src.adrg_engine import ADRGEngine, create_adrg_engine
from src.drg_grouper import DRGGrouper, create_drg_grouper
from src.hybrid_grouper import HybridDRGGrouper, create_hybrid_grouper
from src.ml_predictor import DRGMLPredictor, FeatureEngine
from src.report_generator import HTMLReportGenerator, create_report_generator


# 页面配置
st.set_page_config(
    page_title="DRG 分组辅助决策系统",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 自定义样式
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #2E86AB;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f8ff;
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
    }
    .success-box {
        background-color: #d4edda;
        border-radius: 5px;
        padding: 1rem;
        color: #155724;
    }
    .warning-box {
        background-color: #fff3cd;
        border-radius: 5px;
        padding: 1rem;
        color: #856404;
    }
    .error-box {
        background-color: #f8d7da;
        border-radius: 5px;
        padding: 1rem;
        color: #721c24;
    }
</style>
""", unsafe_allow_html=True)


def init_session_state():
    """初始化会话状态"""
    if 'hybrid_grouper' not in st.session_state:
        st.session_state.hybrid_grouper = None
    if 'ml_predictor' not in st.session_state:
        st.session_state.ml_predictor = None
    if 'ml_trained' not in st.session_state:
        st.session_state.ml_trained = False
    if 'grouping_results' not in st.session_state:
        st.session_state.grouping_results = []
    if 'rules_loaded' not in st.session_state:
        st.session_state.rules_loaded = False


def get_hybrid_grouper(rules_dir: str = None) -> HybridDRGGrouper:
    """获取或初始化混合分组器"""
    if st.session_state.hybrid_grouper is None:
        if rules_dir is None:
            rules_dir = Path(__file__).parent.parent / "rules"
        grouper = create_hybrid_grouper(str(rules_dir))
        st.session_state.hybrid_grouper = grouper
        st.session_state.rules_loaded = True
    return st.session_state.hybrid_grouper


def get_ml_predictor() -> DRGMLPredictor:
    """获取或初始化 ML 预测器"""
    if st.session_state.ml_predictor is None:
        st.session_state.ml_predictor = DRGMLPredictor()
    return st.session_state.ml_predictor


def render_main_page():
    """渲染主页"""
    st.markdown('<p class="main-header">🏥 DRG 分组辅助决策系统</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">基于诊断/手术编码和 DRG 分组规则的智能辅助决策工具</p>', unsafe_allow_html=True)


def render_sidebar():
    """渲染侧边栏"""
    with st.sidebar:
        st.header("⚙️ 系统设置")

        # 规则文件目录
        rules_dir = st.text_input(
            "规则文件目录",
            value=str(Path(__file__).parent.parent / "rules"),
            help="DRG 规则文件所在目录"
        )

        # 模型文件路径
        model_path = st.text_input(
            "模型文件路径",
            value=str(Path(__file__).parent.parent / "models" / "drg_model.joblib"),
            help="训练好的 ML 模型文件路径"
        )

        # 初始化按钮
        if st.button("🔄 初始化系统", use_container_width=True):
            try:
                grouper = get_hybrid_grouper(rules_dir)
                st.session_state.rules_loaded = True
                st.success("✅ 系统初始化成功！")
            except Exception as e:
                st.error(f"❌ 初始化失败: {str(e)}")

        st.divider()

        # 系统状态
        st.subheader("📊 系统状态")
        col1, col2 = st.columns(2)
        with col1:
            rules_status = "✅ 已加载" if st.session_state.rules_loaded else "❌ 未加载"
            st.markdown(f"**规则引擎:** {rules_status}")
        with col2:
            ml_status = "✅ 已训练" if st.session_state.ml_trained else "❌ 未训练"
            st.markdown(f"**ML 模型:** {ml_status}")

        st.divider()

        # 关于
        st.subheader("ℹ️ 关于")
        st.markdown("""
        **DRG 分组辅助决策系统**

        支持规则引擎精确分组和 ML 模型辅助预测双模式。

        - 📋 规则引擎分组
        - 🤖 ML 智能预测
        - 📊 置信度评估
        - 📥 HTML 报告导出
        """)


def render_file_upload():
    """渲染文件上传组件"""
    st.header("📁 数据上传")

    uploaded_file = st.file_uploader(
        "选择患者数据文件（CSV 或 Excel）",
        type=['csv', 'xlsx', 'xls'],
        help="支持 CSV 和 Excel 格式的文件"
    )

    if uploaded_file is not None:
        try:
            # 保存上传的文件
            save_dir = Path(__file__).parent.parent / "data" / "uploads"
            save_dir.mkdir(exist_ok=True)
            save_path = save_dir / uploaded_file.name

            with open(save_path, "wb") as f:
                f.write(uploaded_file.getbuffer())

            # 读取数据
            file_ext = uploaded_file.name.split('.')[-1].lower()
            if file_ext == 'csv':
                df = pd.read_csv(save_path)
            else:
                df = pd.read_excel(save_path)

            st.success(f"✅ 成功读取 {len(df)} 条记录")
            return df, save_path
        except Exception as e:
            st.error(f"❌ 文件读取失败: {str(e)}")
            return None, None
    return None, None


def render_patient_input():
    """渲染单个患者输入表单"""
    st.header("👤 单个患者分组")

    col1, col2, col3 = st.columns(3)

    with col1:
        patient_id = st.text_input("患者ID", value="", help="患者的唯一标识")

    with col2:
        main_diag_code = st.text_input("主要诊断编码（ICD-10）", value="", help="如: J18.900")
        main_diag_name = st.text_input("主要诊断名称", value="", help="如: 肺炎")

    with col3:
        main_proc_code = st.text_input("手术操作编码（ICD-9-CM-3）", value="", help="如: 31.1")
        main_proc_name = st.text_input("手术操作名称", value="", help="如: 气管切开术")

    col4, col5, col6 = st.columns(3)

    with col4:
        age = st.number_input("年龄", min_value=0, max_value=120, value=50)
        gender = st.selectbox("性别", options=["M", "F"], format_func=lambda x: "男" if x == "M" else "女")

    with col5:
        other_diags = st.text_area("其他诊断（每行一个，或分号分隔）", value="", height=80)
        admission_type = st.selectbox(
            "入院类型",
            options=["1", "2", "3", "4", "5"],
            format_func=lambda x: {"1": "急诊", "2": "门诊", "3": "转院", "4": "其他", "5": "计划"}.get(x, x)
        )

    with col6:
        other_procs = st.text_area("其他手术（每行一个，或分号分隔）", value="", height=80)
        weight = st.number_input("体重（kg）", min_value=0.0, max_value=300.0, value=65.0)

    if st.button("🔍 执行分组", type="primary", use_container_width=True):
        if not main_diag_code:
            st.error("请输入主要诊断编码")
            return None

        try:
            # 解析其他诊断
            diagnoses = [Diagnosis(code=main_diag_code, name=main_diag_name, is_main=True)]
            if other_diags:
                for code in other_diags.replace('\n', ';').split(';'):
                    code = code.strip()
                    if code:
                        diagnoses.append(Diagnosis(code=code, is_main=False))

            # 解析手术操作
            procedures = []
            if main_proc_code:
                procedures.append(Procedure(code=main_proc_code, name=main_proc_name, timing="main"))
            if other_procs:
                for code in other_procs.replace('\n', ';').split(';'):
                    code = code.strip()
                    if code:
                        procedures.append(Procedure(code=code, timing="other"))

            # 创建患者案例
            demographics = Demographics(
                age=age,
                gender=gender,
                admission_type=admission_type,
                weight=weight
            )

            patient_case = PatientCase(
                id=patient_id or f"PAT_{datetime.now().strftime('%Y%m%d%H%M%S')}",
                diagnoses=diagnoses,
                procedures=procedures,
                demographics=demographics
            )

            return patient_case
        except Exception as e:
            st.error(f"❌ 患者数据创建失败: {str(e)}")
            return None

    return None


def render_grouping_results(results: list, df: pd.DataFrame = None):
    """渲染分组结果"""
    st.header("📊 分组结果")

    if not results:
        st.info("暂无分组结果，请先上传数据或输入患者信息")
        return

    # 统计信息
    col1, col2, col3, col4 = st.columns(4)

    total = len(results)
    successful = sum(1 for r in results if not isinstance(r.get('result'), ErrorResult))
    failed = total - successful

    with col1:
        st.metric("总记录数", total)
    with col2:
        st.metric("成功分组", successful)
    with col3:
        st.metric("分组失败", failed)
    with col4:
        success_rate = (successful / total * 100) if total > 0 else 0
        st.metric("成功率", f"{success_rate:.1f}%")

    # 分组结果表格
    st.subheader("📋 详细结果")

    # 准备表格数据
    table_data = []
    for i, item in enumerate(results):
        case = item.get('case')
        result = item.get('result')

        if isinstance(result, ErrorResult):
            table_data.append({
                "序号": i + 1,
                "患者ID": case.id if case else "-",
                "主要诊断": case.diagnoses[0].code if case and case.diagnoses else "-",
                "DRG分组": "分组失败",
                "DRG名称": result.message if isinstance(result, ErrorResult) else "-",
                "MDC": "-",
                "ADRG": "-",
                "置信度": "-"
            })
        else:
            table_data.append({
                "序号": i + 1,
                "患者ID": case.id if case else "-",
                "主要诊断": case.diagnoses[0].code if case and case.diagnoses else "-",
                "DRG分组": result.drg_code if result else "-",
                "DRG名称": result.drg_name if result else "-",
                "MDC": result.mdc_code if result else "-",
                "ADRG": result.adrg_code if result else "-",
                "置信度": f"{item.get('confidence', 0) * 100:.1f}%" if item.get('confidence') else "-"
            })

    df_results = pd.DataFrame(table_data)
    st.dataframe(df_results, use_container_width=True, hide_index=True)

    # 导出按钮
    col1, col2 = st.columns(2)

    with col1:
        # CSV 导出
        csv_data = df_results.to_csv(index=False)
        st.download_button(
            label="📥 导出 CSV",
            data=csv_data,
            file_name=f"drg_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            use_container_width=True
        )

    with col2:
        # JSON 导出
        json_data = json.dumps([item if isinstance(item, dict) else {'result': str(item)} for item in results], ensure_ascii=False, indent=2, default=str)
        st.download_button(
            label="📥 导出 JSON",
            data=json_data,
            file_name=f"drg_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
            mime="application/json",
            use_container_width=True
        )


def render_confidence_chart(results: list):
    """渲染置信度可视化"""
    st.header("📈 置信度分析")

    if not results:
        st.info("暂无数据")
        return

    # 提取置信度数据
    confidence_data = []
    for item in results:
        if isinstance(item.get('result'), ErrorResult):
            continue
        conf = item.get('confidence', 0)
        confidence_data.append(conf * 100)

    if not confidence_data:
        st.info("无有效置信度数据")
        return

    col1, col2 = st.columns(2)

    # 置信度分布直方图
    with col1:
        st.subheader("置信度分布")
        chart_data = pd.DataFrame({"置信度": confidence_data})
        st.bar_chart(chart_data)

    # 置信度等级统计
    with col2:
        st.subheader("置信度等级统计")
        high = sum(1 for c in confidence_data if c >= 80)
        medium = sum(1 for c in confidence_data if 60 <= c < 80)
        low = sum(1 for c in confidence_data if c < 60)

        level_data = pd.DataFrame({
            "等级": ["高 (≥80%)", "中 (60-80%)", "低 (<60%)"],
            "数量": [high, medium, low]
        })
        st.dataframe(level_data, hide_index=True)


def render_ml_training():
    """渲染 ML 模型训练界面"""
    st.header("🤖 ML 模型训练")

    with st.expander("📚 训练新模型", expanded=False):
        col1, col2 = st.columns(2)

        with col1:
            training_file = st.file_uploader(
                "选择训练数据文件（CSV）",
                type=['csv'],
                key="training_file"
            )
            drg_column = st.text_input("DRG 标签列名", value="drg_code")

        with col2:
            model_type = st.selectbox(
                "模型类型",
                options=["decision_tree", "xgboost"],
                format_func=lambda x: "决策树" if x == "decision_tree" else "XGBoost"
            )
            max_depth = st.number_input("决策树最大深度", min_value=3, max_value=20, value=10)

        if st.button("🚀 开始训练", type="primary", use_container_width=True):
            if training_file is None:
                st.error("请先选择训练数据文件")
                return

            try:
                with st.spinner("训练中，请稍候..."):
                    # 保存训练文件
                    save_dir = Path(__file__).parent.parent / "data" / "uploads"
                    save_dir.mkdir(exist_ok=True)
                    train_path = save_dir / training_file.name

                    with open(train_path, "wb") as f:
                        f.write(training_file.getbuffer())

                    # 读取数据
                    df = pd.read_csv(train_path)

                    # 训练模型
                    predictor = get_ml_predictor()
                    feature_engine = FeatureEngine()

                    # 准备训练数据
                    cases = []
                    labels = []
                    for _, row in df.iterrows():
                        diag_codes = str(row.get('main_diagnosis', '')).split(';')
                        proc_codes = str(row.get('procedure_code', '')).split(';') if 'procedure_code' in row else []

                        diagnoses = [Diagnosis(code=c.strip(), is_main=i==0) for i, c in enumerate(diag_codes) if c.strip()]
                        procedures = [Procedure(code=c.strip(), timing="main") for c in proc_codes if c.strip()]

                        demo = Demographics(
                            age=int(row.get('age', 0)),
                            gender=str(row.get('gender', 'M')),
                            admission_type=str(row.get('admission_type', '1'))
                        )

                        cases.append(PatientCase(
                            id=str(row.get('patient_id', _)),
                            diagnoses=diagnoses,
                            procedures=procedures,
                            demographics=demo
                        ))
                        labels.append(row.get(drg_column, ''))

                    # 转换特征
                    X = feature_engine.fit_transform(cases)

                    # 训练
                    predictor.train(X, labels, model_type=model_type, max_depth=max_depth)

                    # 保存模型
                    model_dir = Path(__file__).parent.parent / "models"
                    model_dir.mkdir(exist_ok=True)
                    model_path = model_dir / "drg_model.joblib"

                    predictor.save_model(str(model_path))
                    st.session_state.ml_trained = True
                    st.session_state.ml_predictor = predictor

                    st.success(f"✅ 模型训练成功！已保存至 {model_path}")

            except Exception as e:
                st.error(f"❌ 训练失败: {str(e)}")

    # 模型状态
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("📊 模型状态")
        if st.session_state.ml_trained:
            st.success("✅ ML 模型已训练")
        else:
            st.warning("⚠️ ML 模型未训练")

    with col2:
        if st.button("🔄 加载已有模型", use_container_width=True):
            try:
                model_path = Path(__file__).parent.parent / "models" / "drg_model.joblib"
                if model_path.exists():
                    predictor = get_ml_predictor()
                    predictor.load_model(str(model_path))
                    st.session_state.ml_trained = True
                    st.session_state.ml_predictor = predictor
                    st.success("✅ 模型加载成功！")
                else:
                    st.error("模型文件不存在")
            except Exception as e:
                st.error(f"❌ 加载失败: {str(e)}")


def render_rule_management():
    """渲染规则管理界面"""
    st.header("📋 规则管理")

    # 初始化会话状态中的规则数据
    if 'custom_rules' not in st.session_state:
        st.session_state.custom_rules = []
    if 'rules_loaded_content' not in st.session_state:
        st.session_state.rules_loaded_content = None

    # 选项卡：规则列表 | 添加规则 | 测试规则 | 导入导出
    tab1, tab2, tab3, tab4 = st.tabs(["📋 规则列表", "➕ 添加规则", "🧪 测试规则", "📥 导入导出"])

    # ============================================================
    # 选项卡1：规则列表
    # ============================================================
    with tab1:
        st.subheader("当前已加载规则")

        # 加载或刷新规则
        col1, col2 = st.columns([3, 1])
        with col1:
            rules_filter = st.text_input("🔍 搜索规则（按代码或名称）", value="", placeholder="输入 ADRG 代码或名称搜索...")

        with col2:
            refresh = st.button("🔄 刷新", use_container_width=True)

        # 获取规则列表
        try:
            grouper = get_hybrid_grouper()
            all_rules = grouper.drg_grouper.adrg_engine.rule_loader.all_rules if hasattr(grouper, 'drg_grouper') and hasattr(grouper.drg_grouper, 'adrg_engine') else []
            custom_rules = st.session_state.custom_rules
            combined_rules = all_rules + custom_rules
        except Exception as e:
            st.warning(f"规则引擎未初始化: {e}，仅显示自定义规则")
            combined_rules = st.session_state.custom_rules

        # 过滤规则
        filtered_rules = []
        if rules_filter:
            filter_lower = rules_filter.lower()
            for rule in combined_rules:
                if (filter_lower in rule.adrg_code.lower() or
                    filter_lower in rule.adrg_name.lower() or
                    filter_lower in rule.mdc_code.lower()):
                    filtered_rules.append(rule)
        else:
            filtered_rules = combined_rules

        # 按 MDC 分组显示
        if filtered_rules:
            # 统计信息
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("规则总数", len(combined_rules))
            with col2:
                st.metric("过滤后", len(filtered_rules))
            with col3:
                mdc_codes = set(rule.mdc_code for rule in combined_rules)
                st.metric("涉及 MDC", len(mdc_codes))

            # 按 MDC 分组展示
            rules_by_mdc = {}
            for rule in filtered_rules:
                mdc = rule.mdc_code or "Unknown"
                if mdc not in rules_by_mdc:
                    rules_by_mdc[mdc] = []
                rules_by_mdc[mdc].append(rule)

            for mdc_code in sorted(rules_by_mdc.keys()):
                with st.expander(f"📁 MDC {mdc_code} ({len(rules_by_mdc[mdc_code])} 条规则)", expanded=False):
                    mdc_rules = rules_by_mdc[mdc_code]
                    for rule in mdc_rules:
                        col_a, col_b = st.columns([1, 3])
                        with col_a:
                            st.markdown(f"**{rule.adrg_code}**")
                            if rule.is_exclusive:
                                st.markdown("🔒 互斥")
                        with col_b:
                            st.markdown(f"_{rule.adrg_name}_")
                            st.markdown(f"诊断前缀: `{'`, `'.join(rule.diagnosis_prefixes[:5])}{'...' if len(rule.diagnosis_prefixes) > 5 else ''}`")
                            if rule.procedure_prefixes:
                                st.markdown(f"手术前缀: `{'`, `'.join(rule.procedure_prefixes[:5])}{'...' if len(rule.procedure_prefixes) > 5 else ''}`")
                            if rule.age_min or rule.age_max:
                                age_range = f"{rule.age_min or 0}-{rule.age_max or '∞'}"
                                st.markdown(f"年龄: {age_range}")
                            if rule.gender:
                                st.markdown(f"性别: {'男' if rule.gender == 'M' else '女' if rule.gender == 'F' else rule.gender}")

                        st.divider()
        else:
            st.info("暂无规则，请先加载规则文件或添加自定义规则")

    # ============================================================
    # 选项卡2：添加规则
    # ============================================================
    with tab2:
        st.subheader("添加自定义规则")

        with st.form("add_rule_form"):
            col1, col2 = st.columns(2)

            with col1:
                new_adrg_code = st.text_input("ADRG 代码 *", value="", placeholder="如: AB19")
                new_adrg_name = st.text_input("ADRG 名称 *", value="", placeholder="如: 消化系统其他手术")
                new_mdc_code = st.text_input("MDC 代码 *", value="", placeholder="如: FJ")
                new_priority = st.number_input("优先级", min_value=0, max_value=100, value=10)
                new_is_exclusive = st.checkbox("互斥规则")

            with col2:
                new_diag_prefixes = st.text_area("诊断编码前缀（每行一个）", value="", placeholder="K25\nK26\nK35", height=100)
                new_proc_prefixes = st.text_area("手术编码前缀（每行一个）", value="", placeholder="47.0\n53.0", height=100)
                new_require_procedure = st.checkbox("必须包含手术")
                new_grouping_basis = st.text_input("分组依据", value="", placeholder="简要说明分组逻辑")

            col3, col4 = st.columns(2)
            with col3:
                new_age_min = st.number_input("最小年龄", min_value=0, max_value=120, value=0)
                new_gender = st.selectbox("性别要求", options=[None, "M", "F"], format_func=lambda x: "不限" if x is None else ("男" if x == "M" else "女"))

            with col4:
                new_age_max = st.number_input("最大年龄", min_value=0, max_value=120, value=0)
                new_diag_exclude = st.text_input("排除诊断前缀（逗号分隔）", value="")

            submitted = st.form_submit_button("💾 添加规则", use_container_width=True, type="primary")

            if submitted:
                if not new_adrg_code or not new_adrg_name or not new_mdc_code:
                    st.error("请填写必填字段（ADRG 代码、名称、MDC 代码）")
                else:
                    try:
                        from src.adrg_engine import ADRGRule

                        # 解析诊断前缀
                        diag_prefixes = [p.strip() for p in new_diag_prefixes.strip().split('\n') if p.strip()]
                        proc_prefixes = [p.strip() for p in new_proc_prefixes.strip().split('\n') if p.strip()]
                        diag_exclude = [p.strip() for p in new_diag_exclude.split(',') if p.strip()] if new_diag_exclude else []

                        new_rule = ADRGRule(
                            adrg_code=new_adrg_code,
                            adrg_name=new_adrg_name,
                            mdc_code=new_mdc_code,
                            priority=new_priority,
                            is_exclusive=new_is_exclusive,
                            diagnosis_prefixes=diag_prefixes,
                            procedure_prefixes=proc_prefixes,
                            diagnosis_exclude=diag_exclude,
                            require_procedure=new_require_procedure,
                            require_diagnosis=True,
                            age_min=new_age_min if new_age_min > 0 else None,
                            age_max=new_age_max if new_age_max > 0 else None,
                            gender=new_gender,
                            grouping_basis=new_grouping_basis
                        )

                        st.session_state.custom_rules.append(new_rule)
                        st.success(f"✅ 规则 {new_adrg_code} - {new_adrg_name} 已添加！")

                    except Exception as e:
                        st.error(f"❌ 添加规则失败: {str(e)}")

        # 显示已添加的自定义规则
        if st.session_state.custom_rules:
            st.divider()
            st.subheader("🗂️ 已添加的自定义规则")

            custom_df = []
            for rule in st.session_state.custom_rules:
                custom_df.append({
                    "ADRG代码": rule.adrg_code,
                    "ADRG名称": rule.adrg_name,
                    "MDC": rule.mdc_code,
                    "优先级": rule.priority,
                    "互斥": "是" if rule.is_exclusive else "否"
                })

            st.dataframe(pd.DataFrame(custom_df), use_container_width=True, hide_index=True)

            # 删除规则
            if custom_df:
                selected_rule = st.selectbox("选择要删除的规则", options=[r["ADRG代码"] for r in custom_df])
                if st.button("🗑️ 删除选中规则", use_container_width=True):
                    st.session_state.custom_rules = [r for r in st.session_state.custom_rules if r.adrg_code != selected_rule]
                    st.success(f"✅ 规则 {selected_rule} 已删除")
                    st.rerun()

    # ============================================================
    # 选项卡3：测试规则
    # ============================================================
    with tab3:
        st.subheader("测试规则匹配")

        col1, col2 = st.columns(2)

        with col1:
            test_diag = st.text_input("主要诊断编码（ICD-10）", value="J18.900", placeholder="如: J18.900")
            test_diag_name = st.text_input("诊断名称（可选）", value="肺炎", placeholder="如: 肺炎")
            test_procs = st.text_area("手术编码（ICD-9-CM-3，每行一个或分号分隔）", value="31.1", height=80, placeholder="如: 31.1 或 31.1; 31.2")

        with col2:
            test_age = st.number_input("年龄", min_value=0, max_value=120, value=50)
            test_gender = st.selectbox("性别", options=["M", "F"], format_func=lambda x: "男" if x == "M" else "女", index=0)
            test_admission = st.selectbox("入院类型", options=["1", "2", "3", "4", "5"], format_func=lambda x: {"1": "急诊", "2": "门诊", "3": "转院", "4": "其他", "5": "计划"}.get(x, x))

        # 备选诊断
        test_other_diags = st.text_area("其他诊断（可选，每行一个或分号分隔）", value="", height=60, placeholder="如: E11.900; I10")

        if st.button("🧪 执行测试", type="primary", use_container_width=True):
            if not test_diag:
                st.error("请输入主要诊断编码")
            else:
                try:
                    grouper = get_hybrid_grouper()

                    # 解析诊断
                    diagnoses = [Diagnosis(code=test_diag.strip(), name=test_diag_name.strip() if test_diag_name.strip() else None, is_main=True)]
                    if test_other_diags:
                        for code in test_other_diags.replace('\n', ';').split(';'):
                            code = code.strip()
                            if code:
                                diagnoses.append(Diagnosis(code=code, is_main=False))

                    # 解析手术
                    procedures = []
                    if test_procs:
                        for code in test_procs.replace('\n', ';').split(';'):
                            code = code.strip()
                            if code:
                                procedures.append(Procedure(code=code, timing="main"))

                    demo = Demographics(age=test_age, gender=test_gender, admission_type=test_admission)
                    case = PatientCase(
                        id="RULE_TEST",
                        diagnoses=diagnoses,
                        procedures=procedures,
                        demographics=demo
                    )

                    hybrid_result = grouper.run(case)

                    # hybrid_result.rule_result is the actual DRGResult or ErrorResult
                    rule_result = hybrid_result.rule_result

                    if isinstance(rule_result, ErrorResult):
                        st.error(f"分组失败: {rule_result.message}")
                    else:
                        st.success(f"✅ 分组成功！")

                        col_r1, col_r2, col_r3, col_r4 = st.columns(4)
                        with col_r1:
                            st.metric("DRG", rule_result.drg_code)
                        with col_r2:
                            st.metric("DRG名称", rule_result.drg_name)
                        with col_r3:
                            st.metric("MDC", rule_result.mdc_code)
                        with col_r4:
                            st.metric("置信度", f"{hybrid_result.confidence * 100:.1f}%")

                        st.divider()
                        st.subheader("📋 详细信息")

                        detail_json = {
                            "患者ID": case.id,
                            "主要诊断": f"{diagnoses[0].code} {diagnoses[0].name or ''}",
                            "手术操作": [p.code for p in procedures] if procedures else "无",
                            "DRG": rule_result.drg_code,
                            "DRG名称": rule_result.drg_name,
                            "MDC": rule_result.mdc_code,
                            "MDC名称": rule_result.mdc_name if hasattr(rule_result, 'mdc_name') else "-",
                            "ADRG": rule_result.adrg_code if hasattr(rule_result, 'adrg_code') else "-",
                            "分组依据": rule_result.grouping_basis if hasattr(rule_result, 'grouping_basis') else "-",
                            "备选分组": rule_result.alternative_groups if hasattr(rule_result, 'alternative_groups') and rule_result.alternative_groups else []
                        }
                        st.json(detail_json)

                        # 如果有备选分组，显示比较
                        if hasattr(rule_result, 'alternative_groups') and rule_result.alternative_groups:
                            st.divider()
                            st.subheader("🔄 备选分组比较")
                            alt_df = []
                            for alt in rule_result.alternative_groups:
                                alt_df.append({
                                    "DRG代码": alt.get('drg_code', '-'),
                                    "DRG名称": alt.get('drg_name', '-'),
                                    "MDC": alt.get('mdc_code', '-'),
                                    "分组依据": alt.get('grouping_basis', '-')
                                })
                            st.dataframe(pd.DataFrame(alt_df), use_container_width=True, hide_index=True)

                except Exception as e:
                    st.error(f"❌ 测试失败: {str(e)}")

    # ============================================================
    # 选项卡4：导入导出
    # ============================================================
    with tab4:
        st.subheader("规则导入导出")

        # 导出当前规则
        col_exp1, col_exp2 = st.columns(2)

        with col_exp1:
            st.markdown("### 📤 导出规则")
            export_format = st.selectbox("导出格式", options=["YAML", "JSON"], key="export_format")

            if st.button("📥 导出所有规则", use_container_width=True):
                try:
                    grouper = get_hybrid_grouper()
                    all_rules = grouper.drg_grouper.adrg_engine.rule_loader.all_rules if hasattr(grouper, 'drg_grouper') and hasattr(grouper.drg_grouper, 'adrg_engine') else []
                    combined_rules = all_rules + st.session_state.custom_rules

                    if combined_rules:
                        rules_data = {"rules": [rule.to_dict() for rule in combined_rules]}

                        if export_format == "YAML":
                            import yaml
                            export_content = yaml.dump(rules_data, allow_unicode=True, default_flow_style=False)
                            file_name = f"drg_rules_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.yaml"
                            mime_type = "text/yaml"
                        else:
                            export_content = json.dumps(rules_data, ensure_ascii=False, indent=2)
                            file_name = f"drg_rules_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
                            mime_type = "application/json"

                        st.download_button(
                            label=f"⬇️ 下载 {export_format} 文件",
                            data=export_content,
                            file_name=file_name,
                            mime=mime_type,
                            use_container_width=True
                        )
                    else:
                        st.warning("暂无规则可导出")

                except Exception as e:
                    st.error(f"❌ 导出失败: {str(e)}")

            # 导出自定义规则
            if st.session_state.custom_rules:
                if st.button("📤 仅导出自定义规则", use_container_width=True):
                    custom_rules_data = {"rules": [rule.to_dict() for rule in st.session_state.custom_rules]}

                    if export_format == "YAML":
                        import yaml
                        export_content = yaml.dump(custom_rules_data, allow_unicode=True, default_flow_style=False)
                        file_name = f"drg_custom_rules_{datetime.now().strftime('%Y%m%d_%H%M%S')}.yaml"
                        mime_type = "text/yaml"
                    else:
                        export_content = json.dumps(custom_rules_data, ensure_ascii=False, indent=2)
                        file_name = f"drg_custom_rules_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
                        mime_type = "application/json"

                    st.download_button(
                        label=f"⬇️ 下载自定义规则 ({export_format})",
                        data=export_content,
                        file_name=file_name,
                        mime=mime_type,
                        use_container_width=True
                    )

        with col_exp2:
            st.markdown("### 📥 导入规则")

            import_file = st.file_uploader(
                "选择规则文件（YAML 或 JSON）",
                type=['yaml', 'yml', 'json'],
                key="import_rules_file"
            )

            import_mode = st.radio(
                "导入模式",
                options=["replace", "merge", "append"],
                format_func=lambda x: {"replace": "替换现有", "merge": "合并（覆盖同名）", "append": "追加"}.get(x, x),
                horizontal=True
            )

            if import_file and st.button("📥 执行导入", use_container_width=True):
                try:
                    import yaml
                    file_ext = import_file.name.split('.')[-1].lower()

                    if file_ext in ('yaml', 'yml'):
                        rules_content = yaml.safe_load(import_file)
                    else:
                        rules_content = json.loads(import_file)

                    rules_list = rules_content.get('rules', [])
                    st.info(f"文件包含 {len(rules_list)} 条规则")

                    if import_mode == "replace":
                        st.session_state.custom_rules = []
                        for rule_data in rules_list:
                            from src.adrg_engine import ADRGRule
                            st.session_state.custom_rules.append(ADRGRule.from_dict(rule_data))
                        st.success(f"✅ 已替换规则，共导入 {len(rules_list)} 条")

                    elif import_mode == "merge":
                        existing_codes = {r.adrg_code for r in st.session_state.custom_rules}
                        merged_count = 0
                        for rule_data in rules_list:
                            from src.adrg_engine import ADRGRule
                            new_rule = ADRGRule.from_dict(rule_data)
                            if new_rule.adrg_code in existing_codes:
                                # 覆盖现有规则
                                st.session_state.custom_rules = [r if r.adrg_code != new_rule.adrg_code else new_rule for r in st.session_state.custom_rules]
                            else:
                                st.session_state.custom_rules.append(new_rule)
                            merged_count += 1
                        st.success(f"✅ 已合并规则，共处理 {merged_count} 条")

                    else:  # append
                        before_count = len(st.session_state.custom_rules)
                        for rule_data in rules_list:
                            from src.adrg_engine import ADRGRule
                            st.session_state.custom_rules.append(ADRGRule.from_dict(rule_data))
                        added = len(st.session_state.custom_rules) - before_count
                        st.success(f"✅ 已追加规则，新增 {added} 条")

                    st.rerun()

                except Exception as e:
                    st.error(f"❌ 导入失败: {str(e)}")

        # 规则文件格式说明
        st.divider()
        with st.expander("📖 规则文件格式说明", expanded=False):
            st.markdown("""
            ### 规则文件格式

            规则文件支持 **YAML** 或 **JSON** 格式，每条规则包含以下字段：

            | 字段 | 说明 | 必填 |
            |------|------|------|
            | `adrg_code` | ADRG 代码，如 "FJ19" | 是 |
            | `adrg_name` | ADRG 名称，如 "消化系统其他手术" | 是 |
            | `mdc_code` | MDC 代码，如 "FJ" | 是 |
            | `priority` | 优先级（数字越大越高） | 否 |
            | `is_exclusive` | 是否为互斥规则 | 否 |
            | `diagnosis_codes` | 必须包含的诊断编码列表 | 否 |
            | `diagnosis_prefixes` | 诊断编码前缀列表（支持模糊匹配） | 否 |
            | `diagnosis_exclude` | 排除的诊断编码列表 | 否 |
            | `procedure_codes` | 必须包含的手术编码列表 | 否 |
            | `procedure_prefixes` | 手术编码前缀列表 | 否 |
            | `procedure_exclude` | 排除的手术编码列表 | 否 |
            | `require_procedure` | 是否必须包含手术 | 否 |
            | `require_diagnosis` | 是否必须包含诊断 | 否 |
            | `age_min` / `age_max` | 年龄范围 | 否 |
            | `gender` | 性别要求（"M" 或 "F"） | 否 |
            | `grouping_basis` | 分组依据说明 | 否 |

            ### 示例（YAML）

            ```yaml
            rules:
              - adrg_code: "FJ19"
                adrg_name: "消化系统其他手术"
                mdc_code: "FJ"
                priority: 10
                diagnosis_prefixes:
                  - "K25"   # 胃溃疡
                  - "K26"   # 十二指肠溃疡
                procedure_prefixes:
                  - "47.0"  # 阑尾切除术
                  - "53.0"  # 疝修补术
                require_procedure: true
                grouping_basis: "主要诊断为消化系统疾病，伴有消化系统手术操作"
            ```
            """)


def main():
    """主函数"""
    init_session_state()
    render_main_page()
    render_sidebar()

    # 选项卡
    tab1, tab2, tab3, tab4 = st.tabs(["📊 批量分组", "👤 单个患者", "🤖 模型训练", "📋 规则管理"])

    with tab1:
        # 批量分组
        df_uploaded, file_path = render_file_upload()

        if df_uploaded is not None:
            if st.button("🚀 执行批量分组", type="primary", use_container_width=True):
                try:
                    grouper = get_hybrid_grouper()

                    with st.spinner("正在分组，请稍候..."):
                        # 转换为 PatientCase
                        cases = load_patient_cases(str(file_path))

                        # 执行分组
                        results = []
                        for case in cases:
                            result = grouper.run(case)
                            confidence = result.confidence if hasattr(result, 'confidence') and result else 0
                            results.append({
                                'case': case,
                                'result': result,
                                'confidence': confidence
                            })

                        st.session_state.grouping_results = results

                    st.success(f"✅ 分组完成！共处理 {len(results)} 条记录")

                except Exception as e:
                    st.error(f"❌ 分组失败: {str(e)}")

        # 显示结果
        if st.session_state.grouping_results:
            render_grouping_results(st.session_state.grouping_results)
            render_confidence_chart(st.session_state.grouping_results)

            # 生成 HTML 报告
            if st.button("📄 生成 HTML 报告", use_container_width=True):
                try:
                    report_gen = create_report_generator()
                    report_path = report_gen.generate_html(
                        results=st.session_state.grouping_results,
                        output_dir=str(Path(__file__).parent.parent / "reports")
                    )
                    st.success(f"✅ 报告已生成: {report_path}")

                    # 提供下载
                    with open(report_path, 'r', encoding='utf-8') as f:
                        report_content = f.read()
                    st.download_button(
                        label="📥 下载 HTML 报告",
                        data=report_content,
                        file_name=Path(report_path).name,
                        mime="text/html",
                        use_container_width=True
                    )
                except Exception as e:
                    st.error(f"❌ 报告生成失败: {str(e)}")

    with tab2:
        # 单个患者分组
        patient_case = render_patient_input()

        if patient_case is not None:
            try:
                grouper = get_hybrid_grouper()

                with st.spinner("正在分组，请稍候..."):
                    result = grouper.run(patient_case)

                if isinstance(result, ErrorResult):
                    st.error(f"分组失败: {result.message}")
                else:
                    st.success(f"✅ 分组成功！")

                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("DRG 分组", result.drg_code)
                    with col2:
                        st.metric("DRG 名称", result.drg_name)
                    with col3:
                        conf = result.confidence if hasattr(result, 'confidence') and result else 0
                        st.metric("置信度", f"{conf * 100:.1f}%")

                    st.json({
                        "患者ID": patient_case.id,
                        "主要诊断": patient_case.diagnoses[0].code if patient_case.diagnoses else "-",
                        "DRG": result.drg_code,
                        "DRG名称": result.drg_name,
                        "MDC": result.mdc_code,
                        "MDC名称": result.mdc_name,
                        "ADRG": result.adrg_code,
                        "分组依据": result.grouping_basis,
                        "备选分组": result.alternative_groups if hasattr(result, 'alternative_groups') else []
                    })

            except Exception as e:
                st.error(f"❌ 分组失败: {str(e)}")

    with tab3:
        render_ml_training()

    with tab4:
        render_rule_management()


if __name__ == "__main__":
    main()
