"""
DRG 分组辅助决策系统 - 双模式分组模块（规则引擎 + ML）

整合规则引擎和 ML 模型，实现双模式分组：
- 规则引擎给出确定性分组
- ML 模型给出预测置信度
- 两者一致时高可信，不一致时提示人工复核
"""

from typing import List, Optional, Dict, Any, Tuple
from dataclasses import dataclass, field

from src.models import (
    PatientCase,
    DRGResult,
    ErrorResult,
    GroupConfidence,
)
from src.drg_grouper import DRGGrouper
from src.ml_predictor import DRGMLPredictor


@dataclass
class HybridResult:
    """双模式分组结果"""
    rule_result: DRGResult | ErrorResult   # 规则引擎分组结果
    ml_prediction: Optional[str]            # ML 模型预测 DRG 代码
    ml_confidence: Optional[GroupConfidence] # ML 置信度
    is_consistent: bool                     # 规则与 ML 是否一致
    confidence: float                       # 综合置信度 0.0-1.0
    confidence_level: str                   # 置信度等级：高/较高/中/低
    alert_message: str = ""                # 不一致时的提示信息
    grouping_basis: str = ""               # 分组依据说明
    model_used: str = "hybrid"             # 使用的模型

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rule_result": self.rule_result.to_dict() if isinstance(self.rule_result, DRGResult) else None,
            "ml_prediction": self.ml_prediction,
            "ml_confidence": self.ml_confidence.to_dict() if self.ml_confidence else None,
            "is_consistent": self.is_consistent,
            "confidence": self.confidence,
            "confidence_level": self.confidence_level,
            "alert_message": self.alert_message,
            "grouping_basis": self.grouping_basis,
            "model_used": self.model_used,
        }


@dataclass
class ConsistencyReport:
    """分组一致性评估报告"""
    total_cases: int
    consistent_cases: int
    inconsistent_cases: int
    consistency_rate: float
    avg_confidence: float
    alerts: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_cases": self.total_cases,
            "consistent_cases": self.consistent_cases,
            "inconsistent_cases": self.inconsistent_cases,
            "consistency_rate": self.consistency_rate,
            "avg_confidence": self.avg_confidence,
            "alerts": self.alerts
        }


class HybridDRGGrouper:
    """双模式 DRG 分组器（规则引擎 + ML）"""

    def __init__(
        self,
        drg_grouper: DRGGrouper,
        ml_predictor: Optional[DRGMLPredictor] = None
    ):
        """
        初始化双模式分组器

        Args:
            drg_grouper: 规则引擎分组器
            ml_predictor: ML 模型预测器（可选，未训练时仅使用规则引擎）
        """
        self.drg_grouper = drg_grouper
        self.ml_predictor = ml_predictor
        self._ml_available = ml_predictor is not None and ml_predictor._fitted

    def run(self, case: PatientCase) -> HybridResult:
        """
        执行双模式分组

        流程：
        1. 规则引擎给出确定性分组
        2. ML 模型给出预测（如果可用）
        3. 对比结果，计算综合置信度

        Args:
            case: 患者案例

        Returns:
            HybridResult 双模式分组结果
        """
        # 步骤1：规则引擎分组
        rule_result = self.drg_grouper.group(case)

        # 如果规则引擎失败，直接返回
        if isinstance(rule_result, ErrorResult):
            return HybridResult(
                rule_result=rule_result,
                ml_prediction=None,
                ml_confidence=None,
                is_consistent=False,
                confidence=0.0,
                confidence_level="低",
                alert_message=f"规则引擎分组失败：{rule_result.error_message}",
                grouping_basis=f"失败原因：{rule_result.error_message}",
                model_used="rule_engine"
            )

        # 步骤2：ML 模型预测（如果可用）
        ml_prediction = None
        ml_confidence = None

        if self._ml_available and self.ml_predictor is not None:
            try:
                ml_prediction, ml_confidence = self.ml_predictor.predict(case)
            except Exception:
                # ML 预测失败，不影响整体流程
                ml_prediction = None
                ml_confidence = None

        # 步骤3：对比结果，计算综合置信度
        is_consistent = False
        alert_message = ""
        grouping_basis = rule_result.grouping_basis

        if ml_prediction is not None:
            # 规则引擎结果与 ML 预测对比
            # 判断一致：DRG 代码完全相同，或者在备选分组列表中
            is_consistent = (
                ml_prediction == rule_result.drg_code or
                any(alt.get("drg_code") == ml_prediction for alt in rule_result.alternative_groups)
            )

            if not is_consistent:
                alert_message = self.generate_alert(
                    case, rule_result, ml_prediction, ml_confidence
                )
                grouping_basis += f"；⚠️ ML 预测为 {ml_prediction}，与规则引擎结果不一致，建议人工复核"
        else:
            # 无 ML 结果，仅使用规则引擎
            is_consistent = True

        # 步骤4：计算综合置信度
        confidence = self._calculate_confidence(rule_result, ml_confidence, is_consistent)
        confidence_level = self._get_confidence_level(confidence)

        # 步骤5：更新 ML 置信度说明
        if ml_confidence and not is_consistent:
            ml_confidence.explanation = (
                f"{ml_confidence.explanation}；注意：与规则引擎结果 {rule_result.drg_code} 不一致"
            )

        return HybridResult(
            rule_result=rule_result,
            ml_prediction=ml_prediction,
            ml_confidence=ml_confidence,
            is_consistent=is_consistent,
            confidence=confidence,
            confidence_level=confidence_level,
            alert_message=alert_message,
            grouping_basis=grouping_basis,
            model_used="ml_model" if ml_prediction and is_consistent else "rule_engine" if not ml_prediction else "hybrid"
        )

    def run_batch(self, cases: List[PatientCase]) -> List[HybridResult]:
        """
        批量执行双模式分组

        Args:
            cases: 患者案例列表

        Returns:
            分组结果列表
        """
        return [self.run(case) for case in cases]

    def generate_alert(
        self,
        case: PatientCase,
        rule_result: DRGResult,
        ml_prediction: str,
        ml_confidence: Optional[GroupConfidence]
    ) -> str:
        """
        生成不一致警告信息

        Args:
            case: 患者案例
            rule_result: 规则引擎分组结果
            ml_prediction: ML 模型预测 DRG 代码
            ml_confidence: ML 置信度

        Returns:
            警告信息字符串
        """
        alert_parts = []

        # 基本警告
        alert_parts.append(
            f"⚠️ 分组不一致：规则引擎分组为 {rule_result.drg_code} ({rule_result.drg_name})，"
            f"ML 模型预测为 {ml_prediction}"
        )

        # ML 置信度分析
        if ml_confidence:
            if ml_confidence.confidence >= 0.8:
                alert_parts.append(f"ML 模型置信度较高（{ml_confidence.confidence:.1%}），建议优先考虑 ML 结果")
            elif ml_confidence.confidence >= 0.5:
                alert_parts.append(f"ML 模型置信度中等（{ml_confidence.confidence:.1%}），建议人工复核")
            else:
                alert_parts.append(f"ML 模型置信度较低（{ml_confidence.confidence:.1%}），建议以规则引擎结果为准")

        # 主要诊断和手术信息
        main_diag = case.main_diagnosis
        if main_diag:
            alert_parts.append(f"主要诊断：{main_diag.code} ({main_diag.name})")

        if case.procedures:
            main_proc = case.main_procedure
            if main_proc:
                alert_parts.append(f"主要手术：{main_proc.code} ({main_proc.name})")

        # 备选分组提示
        if rule_result.alternative_groups:
            alt_codes = [alt.get("drg_code") for alt in rule_result.alternative_groups[:3]]
            alert_parts.append(f"规则引擎备选分组：{', '.join(alt_codes)}")

        # 建议
        alert_parts.append("建议：请临床医生或编码员根据患者实际情况确认最终分组")

        return "\n".join(alert_parts)

    def evaluate_consistency(
        self,
        cases: List[PatientCase],
        results: List[HybridResult]
    ) -> ConsistencyReport:
        """
        评估批量分组的一致性

        Args:
            cases: 患者案例列表
            results: 对应的分组结果列表

        Returns:
            ConsistencyReport 一致性评估报告
        """
        if len(cases) != len(results):
            raise ValueError("cases 和 results 长度必须一致")

        total = len(cases)
        consistent = sum(1 for r in results if r.is_consistent)
        inconsistent = total - consistent

        confidences = [r.confidence for r in results if r.confidence > 0]
        avg_conf = sum(confidences) / len(confidences) if confidences else 0.0

        # 收集警告信息
        alerts = []
        for case, result in zip(cases, results):
            if not result.is_consistent:
                alerts.append({
                    "case_id": case.id,
                    "rule_drg": result.rule_result.drg_code if isinstance(result.rule_result, DRGResult) else "N/A",
                    "ml_drg": result.ml_prediction or "N/A",
                    "confidence": result.confidence,
                    "alert": result.alert_message
                })

        return ConsistencyReport(
            total_cases=total,
            consistent_cases=consistent,
            inconsistent_cases=inconsistent,
            consistency_rate=consistent / total if total > 0 else 0.0,
            avg_confidence=avg_conf,
            alerts=alerts
        )

    def confidence_calibration(
        self,
        cases: List[PatientCase],
        results: List[HybridResult],
        true_labels: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        置信度校准

        分析当前置信度与实际分组的关系，提供校准建议

        Args:
            cases: 患者案例列表
            results: 分组结果列表
            true_labels: 真实 DRG 标签（如果有，用于校准）

        Returns:
            校准分析结果
        """
        if len(cases) != len(results):
            raise ValueError("cases 和 results 长度必须一致")

        # 统计分析
        high_conf = [r for r in results if r.confidence_level == "高"]
        medium_conf = [r for r in results if r.confidence_level in ("较高", "中")]
        low_conf = [r for r in results if r.confidence_level == "低"]

        analysis = {
            "total_cases": len(cases),
            "confidence_distribution": {
                "高": len(high_conf),
                "较高/中": len(medium_conf),
                "低": len(low_conf)
            },
            "avg_confidence": sum(r.confidence for r in results) / len(results) if results else 0,
            "consistent_rate": sum(1 for r in results if r.is_consistent) / len(results) if results else 0,
            "ml_usage_rate": sum(1 for r in results if r.ml_prediction is not None) / len(results) if results else 0,
            "calibration_suggestions": []
        }

        # 如果有真实标签，计算准确率
        if true_labels and len(true_labels) == len(results):
            rule_correct = 0
            ml_correct = 0
            hybrid_correct = 0

            for result, true_label in zip(results, true_labels):
                rule_code = result.rule_result.drg_code if isinstance(result.rule_result, DRGResult) else ""
                ml_code = result.ml_prediction or ""

                if rule_code == true_label:
                    rule_correct += 1
                if ml_code == true_label:
                    ml_correct += 1
                # 以综合置信度高的结果为准
                if result.confidence >= 0.7 and rule_code == true_label:
                    hybrid_correct += 1
                elif result.confidence < 0.7 and ml_code == true_label:
                    hybrid_correct += 1

            analysis["accuracy"] = {
                "rule_engine": rule_correct / len(results),
                "ml_model": ml_correct / len(results),
                "hybrid": hybrid_correct / len(results)
            }

            # 置信度-准确率对比
            for threshold in [0.9, 0.8, 0.7, 0.5]:
                subset = [r for r in results if r.confidence >= threshold]
                if subset and true_labels:
                    correct = sum(
                        1 for r, t in zip(subset, [r.rule_result.drg_code if isinstance(r.rule_result, DRGResult) else "" for r in subset])
                        if t == true_labels[results.index(r)]
                    )
                    acc = correct / len(subset) if subset else 0
                    analysis["calibration_suggestions"].append(
                        f"置信度 ≥ {threshold}: 样本数 {len(subset)}，准确率 {acc:.1%}"
                    )

        # 生成校准建议
        if analysis["avg_confidence"] > 0.95:
            analysis["calibration_suggestions"].append(
                "置信度普遍偏高，建议检查规则引擎是否过于宽松"
            )
        elif analysis["avg_confidence"] < 0.6:
            analysis["calibration_suggestions"].append(
                "置信度普遍偏低，建议优化 ML 模型或增加训练数据"
            )

        if analysis["consistent_rate"] < 0.8:
            analysis["calibration_suggestions"].append(
                "规则引擎与 ML 模型一致性较低，建议分析差异原因并优化"
            )

        return analysis

    def _calculate_confidence(
        self,
        rule_result: DRGResult,
        ml_confidence: Optional[GroupConfidence],
        is_consistent: bool
    ) -> float:
        """
        计算综合置信度

        策略：
        - 规则引擎给出基础置信度
        - ML 可用时，结合 ML 置信度
        - 一致时提高置信度，不一致时降低置信度

        Args:
            rule_result: 规则引擎结果
            ml_confidence: ML 置信度
            is_consistent: 是否一致

        Returns:
            综合置信度 0.0-1.0
        """
        # 规则引擎置信度（使用 drg_grouper 的 get_confidence）
        from src.drg_grouper import DRGGrouper

        # 基础置信度
        if rule_result.alternative_groups:
            base_conf = 0.75 - 0.03 * len(rule_result.alternative_groups)
        else:
            base_conf = 0.85

        if not is_consistent:
            base_conf -= 0.15

        # 如果 ML 可用，结合 ML 置信度
        if ml_confidence is not None:
            # ML 置信度权重
            ml_weight = 0.3
            rule_weight = 0.7

            # ML 置信度高时，提升整体置信度
            if is_consistent:
                combined = rule_weight * base_conf + ml_weight * ml_confidence.confidence
                # 一致时额外加分
                combined = min(1.0, combined + 0.05)
            else:
                # 不一致时，以规则引擎为准，ML 置信度作为参考
                combined = rule_weight * base_conf + ml_weight * (1 - ml_confidence.confidence) * 0.5

            return max(0.3, min(1.0, combined))
        else:
            return max(0.3, min(1.0, base_conf))

    def _get_confidence_level(self, confidence: float) -> str:
        """根据置信度值返回置信度等级"""
        if confidence >= 0.85:
            return "高"
        elif confidence >= 0.7:
            return "较高"
        elif confidence >= 0.5:
            return "中"
        else:
            return "低"

    def get_summary(self, results: List[HybridResult]) -> Dict[str, Any]:
        """
        获取分组结果摘要

        Args:
            results: 分组结果列表

        Returns:
            摘要信息
        """
        if not results:
            return {"total": 0}

        drg_counts: Dict[str, int] = {}
        for r in results:
            if isinstance(r.rule_result, DRGResult):
                code = r.rule_result.drg_code
                drg_counts[code] = drg_counts.get(code, 0) + 1

        return {
            "total": len(results),
            "consistent": sum(1 for r in results if r.is_consistent),
            "inconsistent": sum(1 for r in results if not r.is_consistent),
            "avg_confidence": sum(r.confidence for r in results) / len(results),
            "high_confidence_count": sum(1 for r in results if r.confidence_level == "高"),
            "top_drg": sorted(drg_counts.items(), key=lambda x: x[1], reverse=True)[:5],
            "ml_used_count": sum(1 for r in results if r.ml_prediction is not None)
        }


def create_hybrid_grouper(
    rules_dir: Optional[str] = None,
    model_path: Optional[str] = None,
    mdc_rules_file: Optional[str] = None
) -> HybridDRGGrouper:
    """
    创建双模式分组器

    Args:
        rules_dir: ADRG 规则文件目录
        model_path: 训练好的 ML 模型文件路径（可选）
        mdc_rules_file: MDC 规则文件（YAML/JSON，可选）

    Returns:
        HybridDRGGrouper 实例
    """
    from src.drg_grouper import create_drg_grouper

    # 创建规则引擎分组器
    drg_grouper = create_drg_grouper(rules_dir, mdc_rules_file)

    # 创建 ML 预测器（如果模型文件存在）
    ml_predictor = None
    if model_path:
        try:
            ml_predictor = DRGMLPredictor()
            ml_predictor.load_model(model_path)
        except Exception as e:
            print(f"警告：无法加载 ML 模型 ({model_path}): {e}")
            ml_predictor = None

    return HybridDRGGrouper(drg_grouper=drg_grouper, ml_predictor=ml_predictor)


if __name__ == "__main__":
    # 简单测试
    from pathlib import Path
    from src.models import Diagnosis, Procedure, Demographics

    # 创建测试案例
    case1 = PatientCase(
        id="TEST001",
        diagnoses=[
            Diagnosis(code="J18.900", name="肺炎", is_main=True),
            Diagnosis(code="E11.900", name="2型糖尿病")
        ],
        procedures=[
            Procedure(code="31.7400", name="气管插管", timing="primary")
        ],
        demographics=Demographics(age=65, gender="男")
    )

    case2 = PatientCase(
        id="TEST002",
        diagnoses=[
            Diagnosis(code="O80.900", name="足月单胎分娩", is_main=True)
        ],
        procedures=[],
        demographics=Demographics(age=28, gender="女")
    )

    case3 = PatientCase(
        id="TEST003",
        diagnoses=[
            Diagnosis(code="I21.900", name="急性心肌梗死", is_main=True),
            Diagnosis(code="E11.900", name="2型糖尿病"),
            Diagnosis(code="I10.000", name="高血压")
        ],
        procedures=[
            Procedure(code="36.0700", name="药物洗脱冠状动脉支架置入", timing="primary")
        ],
        demographics=Demographics(age=72, gender="男")
    )

    # 创建双模式分组器（无 ML 模型，仅测试规则引擎）
    rules_dir = Path("rules")
    hybrid_grouper = create_hybrid_grouper(
        str(rules_dir) if rules_dir.exists() else None,
        None  # 无 ML 模型
    )

    print("=" * 70)
    print("DRG 双模式分组测试（仅规则引擎模式）")
    print("=" * 70)

    results = hybrid_grouper.run_batch([case1, case2, case3])

    for case, result in zip([case1, case2, case3], results):
        print(f"\n患者案例: {case.id}")
        print(f"  主要诊断: {case.main_diagnosis}")

        if isinstance(result.rule_result, ErrorResult):
            print(f"  ❌ 分组失败: {result.rule_result.error_message}")
            continue

        print(f"  ✅ 规则引擎 DRG: {result.rule_result.drg_code} ({result.rule_result.drg_name})")
        print(f"  📊 综合置信度: {result.confidence:.1%} ({result.confidence_level})")
        print(f"  🔍 模型使用: {result.model_used}")

        if result.ml_prediction:
            print(f"  🤖 ML 预测: {result.ml_prediction}")
            print(f"  📈 ML 置信度: {result.ml_confidence.confidence:.1%}" if result.ml_confidence else "")

        if not result.is_consistent:
            print(f"  ⚠️ 警告:\n{result.alert_message}")

        print(f"  📝 分组依据: {result.grouping_basis}")

    # 批量一致性评估
    print("\n" + "=" * 70)
    print("批量一致性评估")
    print("=" * 70)

    report = hybrid_grouper.evaluate_consistency([case1, case2, case3], results)
    print(f"总案例数: {report.total_cases}")
    print(f"一致: {report.consistent_cases} ({report.consistency_rate:.1%})")
    print(f"不一致: {report.inconsistent_cases}")
    print(f"平均置信度: {report.avg_confidence:.1%}")

    summary = hybrid_grouper.get_summary(results)
    print(f"\n结果摘要: {summary}")

    print("\n" + "=" * 70)
