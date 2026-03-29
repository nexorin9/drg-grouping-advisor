"""
DRG 分组辅助决策系统 - FastAPI 服务器

提供 REST API 接口：
- /health - 健康检查
- /group - 单个患者分组
- /group/batch - 批量分组
- /group/upload - 文件上传分组
- /model/train - 模型训练
"""

import os
import tempfile
import shutil
from pathlib import Path
from typing import List, Optional, Dict, Any
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, UploadFile, Form, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse, FileResponse
from pydantic import BaseModel, Field

from src.models import (
    PatientCase, Diagnosis, Procedure, Demographics,
    DRGResult, ErrorResult, GroupConfidence
)
from src.data_loader import load_patient_cases
from src.hybrid_grouper import HybridDRGGrouper, HybridResult
from src.ml_predictor import DRGMLPredictor


# ==================== Pydantic 请求/响应模型 ====================

class DiagnosisRequest(BaseModel):
    """诊断请求模型"""
    code: str = Field(..., description="ICD-10 诊断编码")
    name: str = Field("", description="诊断名称")
    is_main: bool = Field(False, description="是否为主要诊断")


class ProcedureRequest(BaseModel):
    """手术/操作请求模型"""
    code: str = Field(..., description="ICD-9-CM-3 手术编码")
    name: str = Field("", description="手术名称")
    timing: str = Field("primary", description="手术时机：primary/secondary")


class DemographicsRequest(BaseModel):
    """人口统计学请求模型"""
    age: int = Field(..., description="年龄")
    gender: str = Field("未知", description="性别：男/女/未知")
    weight: Optional[float] = Field(None, description="体重（kg）")
    height: Optional[float] = Field(None, description="身高（cm）")
    admission_type: str = Field("普通", description="入院类型")
    discharge_type: str = Field("治愈", description="出院类型")


class PatientCaseRequest(BaseModel):
    """患者案例请求模型"""
    id: str = Field(..., description="案例唯一标识")
    diagnoses: List[DiagnosisRequest] = Field(..., description="诊断列表")
    procedures: List[ProcedureRequest] = Field(default_factory=list, description="手术/操作列表")
    demographics: Optional[DemographicsRequest] = Field(None, description="人口统计学信息")
    admission_date: Optional[str] = Field(None, description="入院日期 YYYY-MM-DD")
    discharge_date: Optional[str] = Field(None, description="出院日期 YYYY-MM-DD")
    total_cost: Optional[float] = Field(None, description="总费用")
    hospital_name: str = Field("", description="医院名称")


class GroupResponse(BaseModel):
    """分组响应模型"""
    case_id: str
    success: bool
    result: Optional[Dict[str, Any]] = None
    error: Optional[Dict[str, Any]] = None


class BatchGroupRequest(BaseModel):
    """批量分组请求模型"""
    cases: List[PatientCaseRequest] = Field(..., description="患者案例列表")


class BatchGroupResponse(BaseModel):
    """批量分组响应模型"""
    total: int
    success_count: int
    error_count: int
    results: List[GroupResponse]
    summary: Optional[Dict[str, Any]] = None


class TrainRequest(BaseModel):
    """模型训练请求模型"""
    data_file: str = Field(..., description="训练数据文件路径（CSV/Excel）")
    drg_column: str = Field("drg_code", description="DRG 标签列名")
    model_type: str = Field("decision_tree", description="模型类型：decision_tree/xgboost")
    model_output: str = Field("models/drg_model.joblib", description="模型输出路径")
    max_depth: Optional[int] = Field(None, description="决策树最大深度")
    cv_folds: int = Field(3, description="交叉验证折数")


class TrainResponse(BaseModel):
    """模型训练响应模型"""
    success: bool
    message: str
    model_path: Optional[str] = None
    accuracy: Optional[float] = None
    cv_accuracy: Optional[float] = None
    feature_count: Optional[int] = None
    class_count: Optional[int] = None


class HealthResponse(BaseModel):
    """健康检查响应模型"""
    status: str
    version: str
    rules_loaded: bool
    mdc_codes: List[str]
    model_loaded: bool
    model_path: Optional[str] = None


# ==================== 应用状态管理 ====================

class AppState:
    """应用全局状态"""
    hybrid_grouper: Optional[HybridDRGGrouper] = None
    ml_predictor: Optional[DRGMLPredictor] = None
    rules_dir: Optional[str] = None
    model_path: Optional[str] = None

    def __init__(self):
        self.hybrid_grouper = None
        self.ml_predictor = None
        self.rules_dir = None
        self.model_path = None

    def initialize(self, rules_dir: Optional[str] = None, model_path: Optional[str] = None):
        """初始化分组器"""
        from src.drg_grouper import create_drg_grouper
        from src.drg_grouper import DRGGrouper
        from src.mdc_classifier import MDCClassifier
        from src.adrg_engine import ADRGEngine

        # 转换 rules_dir 为 Path 对象
        rules_path = Path(rules_dir) if rules_dir else None

        # 初始化规则引擎
        mdc_classifier = MDCClassifier()
        adrg_engine = ADRGEngine(rules_path)
        adrg_engine.load_rules(rules_path)
        drg_grouper = DRGGrouper(mdc_classifier=mdc_classifier, adrg_engine=adrg_engine)
        self.hybrid_grouper = HybridDRGGrouper(drg_grouper=drg_grouper)
        self.rules_dir = rules_path  # 保存 Path 对象以保持一致性

        # 加载已有模型
        model_path_obj = Path(model_path) if model_path else None
        if model_path_obj and model_path_obj.exists():
            try:
                self.ml_predictor = DRGMLPredictor()
                self.ml_predictor.load_model(model_path)
                # 重新初始化混合分组器（带 ML 模型）
                self.hybrid_grouper = HybridDRGGrouper(
                    drg_grouper=drg_grouper,
                    ml_predictor=self.ml_predictor
                )
                self.model_path = model_path
            except Exception as e:
                print(f"警告：无法加载模型 {model_path}: {e}")
                self.ml_predictor = None


# 全局状态实例
app_state = AppState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理"""
    # 启动时初始化
    rules_dir = os.environ.get("DRG_RULES_DIR", "rules")
    model_path = os.environ.get("DRG_MODEL_PATH", "models/drg_model.joblib")

    if Path(rules_dir).exists():
        app_state.initialize(rules_dir, model_path)

    yield

    # 关闭时清理
    app_state.hybrid_grouper = None
    app_state.ml_predictor = None


# ==================== FastAPI 应用 ====================

app = FastAPI(
    title="DRG 分组辅助决策系统 API",
    description="基于诊断/手术编码和 DRG 分组规则，辅助临床医生和信息科选择正确的 DRG 分组",
    version="1.0.0",
    lifespan=lifespan
)


# ==================== 辅助函数 ====================

def case_request_to_patient_case(request: PatientCaseRequest) -> PatientCase:
    """将请求模型转换为 PatientCase"""
    diagnoses = [
        Diagnosis(
            code=d.code,
            name=d.name,
            is_main=d.is_main
        ) for d in request.diagnoses
    ]

    procedures = [
        Procedure(
            code=p.code,
            name=p.name,
            timing=p.timing
        ) for p in request.procedures
    ]

    demographics = None
    if request.demographics:
        d = request.demographics
        demographics = Demographics(
            age=d.age,
            gender=d.gender,
            weight=d.weight,
            height=d.height,
            admission_type=d.admission_type,
            discharge_type=d.discharge_type
        )

    return PatientCase(
        id=request.id,
        diagnoses=diagnoses,
        procedures=procedures,
        demographics=demographics,
        admission_date=request.admission_date,
        discharge_date=request.discharge_date,
        total_cost=request.total_cost,
        hospital_name=request.hospital_name
    )


def hybrid_result_to_dict(result: HybridResult) -> Dict[str, Any]:
    """将 HybridResult 转换为字典"""
    if isinstance(result.rule_result, ErrorResult):
        return {
            "case_id": result.rule_result.case_id,
            "error": {
                "code": result.rule_result.error_code,
                "message": result.rule_result.error_message,
                "suggestion": result.rule_result.suggestion
            }
        }

    return {
        "case_id": result.rule_result.case_id if hasattr(result.rule_result, 'case_id') else "",
        "drg_code": result.rule_result.drg_code,
        "drg_name": result.rule_result.drg_name,
        "mdc_code": result.rule_result.mdc_code,
        "mdc_name": result.rule_result.mdc_name,
        "adrg_code": result.rule_result.adrg_code,
        "adrg_name": result.rule_result.adrg_name,
        "grouping_basis": result.grouping_basis,
        "alternative_groups": result.rule_result.alternative_groups,
        "confidence": result.confidence,
        "confidence_level": result.confidence_level,
        "is_consistent": result.is_consistent,
        "ml_prediction": result.ml_prediction,
        "ml_confidence": result.ml_confidence.to_dict() if result.ml_confidence else None,
        "alert_message": result.alert_message,
        "model_used": result.model_used
    }


# ==================== API 路由 ====================

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """
    健康检查接口

    返回系统当前状态：
    - 规则引擎是否已加载
    - 支持的 MDC 代码列表
    - ML 模型是否已加载
    """
    mdc_codes = []
    rules_loaded = False

    if app_state.hybrid_grouper and app_state.hybrid_grouper.drg_grouper:
        rules_loaded = True
        mdc_codes = app_state.hybrid_grouper.drg_grouper.mdc_classifier.get_all_mdc_codes()

    return HealthResponse(
        status="healthy" if rules_loaded else "degraded",
        version="1.0.0",
        rules_loaded=rules_loaded,
        mdc_codes=mdc_codes,
        model_loaded=app_state.ml_predictor is not None and app_state.ml_predictor._fitted,
        model_path=app_state.model_path
    )


@app.post("/group", response_model=GroupResponse)
async def group_single_case(request: PatientCaseRequest):
    """
    单个患者 DRG 分组接口

    接收患者诊断和手术信息，返回 DRG 分组结果
    """
    if not app_state.hybrid_grouper:
        raise HTTPException(status_code=503, detail="分组器未初始化，请检查规则文件")

    try:
        # 转换请求为 PatientCase
        case = case_request_to_patient_case(request)

        # 执行分组
        result = app_state.hybrid_grouper.run(case)

        # 转换结果
        result_dict = hybrid_result_to_dict(result)

        return GroupResponse(
            case_id=request.id,
            success=isinstance(result.rule_result, DRGResult),
            result=result_dict if isinstance(result.rule_result, DRGResult) else None,
            error=result_dict if isinstance(result.rule_result, ErrorResult) else None
        )

    except Exception as e:
        return GroupResponse(
            case_id=request.id,
            success=False,
            error={
                "code": "E999",
                "message": f"分组过程出错: {str(e)}",
                "suggestion": "请检查输入数据格式是否正确"
            }
        )


@app.post("/group/batch", response_model=BatchGroupResponse)
async def group_batch(request: BatchGroupRequest):
    """
    批量患者 DRG 分组接口

    接收多个患者案例，返回分组结果列表和统计信息
    """
    if not app_state.hybrid_grouper:
        raise HTTPException(status_code=503, detail="分组器未初始化，请检查规则文件")

    try:
        cases = [case_request_to_patient_case(c) for c in request.cases]
        results = app_state.hybrid_grouper.run_batch(cases)

        # 转换结果
        response_results = []
        success_count = 0
        error_count = 0

        for case, result in zip(request.cases, results):
            result_dict = hybrid_result_to_dict(result)
            is_success = isinstance(result.rule_result, DRGResult)

            if is_success:
                success_count += 1
            else:
                error_count += 1

            response_results.append(GroupResponse(
                case_id=case.id,
                success=is_success,
                result=result_dict if is_success else None,
                error=result_dict if not is_success else None
            ))

        # 生成统计摘要
        summary = app_state.hybrid_grouper.get_summary(results)

        return BatchGroupResponse(
            total=len(request.cases),
            success_count=success_count,
            error_count=error_count,
            results=response_results,
            summary=summary
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"批量分组出错: {str(e)}")


@app.post("/group/upload", response_model=BatchGroupResponse)
async def group_upload(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(..., description="患者数据文件（CSV/Excel）"),
    rules_dir: Optional[str] = Form(None, description="规则文件目录（可选）")
):
    """
    文件上传分组接口

    上传包含患者数据的 CSV/Excel 文件，返回分组结果
    """
    if not app_state.hybrid_grouper:
        raise HTTPException(status_code=503, detail="分组器未初始化，请检查规则文件")

    # 验证文件类型
    allowed_extensions = {".csv", ".xlsx", ".xls"}
    file_ext = Path(file.filename).suffix.lower() if file.filename else ""

    if file_ext not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"不支持的文件格式: {file_ext}，仅支持 CSV 和 Excel 文件"
        )

    try:
        # 保存上传文件到临时目录
        with tempfile.NamedTemporaryFile(delete=False, suffix=file_ext) as tmp_file:
            shutil.copyfileobj(file.file, tmp_file)
            tmp_path = tmp_file.name

        try:
            # 加载患者数据
            cases = load_patient_cases(tmp_path)

            if not cases:
                raise HTTPException(status_code=400, detail="文件中未找到有效的患者数据")

            # 执行分组
            results = app_state.hybrid_grouper.run_batch(cases)

            # 转换结果
            response_results = []
            success_count = 0
            error_count = 0

            for case, result in zip(cases, results):
                result_dict = hybrid_result_to_dict(result)
                is_success = isinstance(result.rule_result, DRGResult)

                if is_success:
                    success_count += 1
                else:
                    error_count += 1

                response_results.append(GroupResponse(
                    case_id=case.id,
                    success=is_success,
                    result=result_dict if is_success else None,
                    error=result_dict if not is_success else None
                ))

            # 生成统计摘要
            summary = app_state.hybrid_grouper.get_summary(results)

            return BatchGroupResponse(
                total=len(cases),
                success_count=success_count,
                error_count=error_count,
                results=response_results,
                summary=summary
            )

        finally:
            # 清理临时文件
            if Path(tmp_path).exists():
                os.unlink(tmp_path)

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"文件处理出错: {str(e)}")


@app.post("/model/train", response_model=TrainResponse)
async def train_model(request: TrainRequest):
    """
    模型训练接口

    使用历史已分组数据训练 DRG 预测模型
    """
    try:
        # 检查数据文件是否存在
        if not Path(request.data_file).exists():
            raise HTTPException(status_code=400, detail=f"训练数据文件不存在: {request.data_file}")

        # 创建输出目录
        output_path = Path(request.model_output)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # 加载训练数据
        cases = load_patient_cases(request.data_file)

        if len(cases) < 10:
            raise HTTPException(status_code=400, detail="训练数据不足，至少需要 10 条记录")

        # 提取标签（从病例 ID 或规则引擎分组结果）
        # 这里假设 patients_labeled.csv 格式包含 drg_code 列
        import pandas as pd
        df = pd.read_csv(request.data_file)

        if request.drg_column not in df.columns:
            raise HTTPException(
                status_code=400,
                detail=f"DRG 标签列 '{request.drg_column}' 不存在于数据文件中"
            )

        labels = df[request.drg_column].tolist()

        # 确保案例数量与标签数量一致
        if len(cases) != len(labels):
            # 取较小值
            min_len = min(len(cases), len(labels))
            cases = cases[:min_len]
            labels = labels[:min_len]

        # 创建 ML 预测器
        predictor = DRGMLPredictor()

        # 训练模型
        model_type = request.model_type.lower() if request.model_type else "decision_tree"
        predictor.train(
            cases=cases,
            labels=labels,
            model_type=model_type,
            max_depth=request.max_depth
        )

        # 保存模型
        predictor.save_model(str(output_path))

        # 交叉验证
        cv_accuracy = None
        if request.cv_folds > 1:
            cv_accuracy = predictor.cross_validate(cases, labels, cv=request.cv_folds)

        # 评估准确率 - 直接实例化避免 create_drg_grouper 的类型问题
        from src.drg_grouper import DRGGrouper
        from src.adrg_engine import ADRGEngine
        from src.mdc_classifier import MDCClassifier
        adrg_engine = ADRGEngine(app_state.rules_dir)
        adrg_engine.load_rules(app_state.rules_dir)
        drg_grouper = DRGGrouper(
            mdc_classifier=MDCClassifier(),
            adrg_engine=adrg_engine
        )
        correct = 0
        for case, label in zip(cases[:100], labels[:100]):  # 最多评估 100 条
            result = drg_grouper.group(case)
            if isinstance(result, DRGResult) and result.drg_code == label:
                correct += 1
        accuracy = correct / min(len(cases), 100) if cases else 0

        # 更新全局状态
        app_state.ml_predictor = predictor
        app_state.model_path = str(output_path)
        app_state.hybrid_grouper = HybridDRGGrouper(
            drg_grouper=app_state.hybrid_grouper.drg_grouper,
            ml_predictor=predictor
        )

        return TrainResponse(
            success=True,
            message="模型训练完成",
            model_path=str(output_path),
            accuracy=accuracy,
            cv_accuracy=cv_accuracy,
            feature_count=len(predictor.feature_engine_.all_diag_codes_) + len(predictor.feature_engine_.all_proc_codes_) + 10,
            class_count=len(predictor.label_encoder_.classes_)
        )

    except HTTPException:
        raise
    except Exception as e:
        return TrainResponse(
            success=False,
            message=f"模型训练失败: {str(e)}"
        )


@app.get("/")
async def root():
    """根路径 - 返回 API 信息"""
    return {
        "name": "DRG 分组辅助决策系统 API",
        "version": "1.0.0",
        "endpoints": {
            "health": "GET /health",
            "group_single": "POST /group",
            "group_batch": "POST /group/batch",
            "group_upload": "POST /group/upload",
            "train_model": "POST /model/train"
        }
    }


# ==================== 主入口 ====================

if __name__ == "__main__":
    import uvicorn

    # 默认配置
    host = os.environ.get("DRG_API_HOST", "0.0.0.0")
    port = int(os.environ.get("DRG_API_PORT", "8000"))

    print(f"启动 DRG 分组 API 服务器: http://{host}:{port}")
    print(f"文档地址: http://{host}:{port}/docs")

    uvicorn.run(
        "api_server:app",
        host=host,
        port=port,
        reload=True
    )