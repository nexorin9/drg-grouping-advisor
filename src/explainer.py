"""
DRG 分组辅助决策系统 - 分组差异解释模块

当规则引擎和 ML 模型结果不一致时，详细解释差异原因，
指出哪个分组更可能正确及依据，并建议替代分组方案。
"""

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any, Tuple
from enum import Enum

from src.models import (
    PatientCase,
    DRGResult,
    ErrorResult,
    GroupConfidence,
    Diagnosis,
    Procedure,
)


class RecommendationLevel(Enum):
    """推荐等级"""
    HIGH = "高"          # 强烈推荐
    MEDIUM = "中"        # 中等推荐
    LOW = "低"           # 低推荐
    MANUAL_REVIEW = "人工复核"  # 需要人工复核


@dataclass
class DiscrepancyDetail:
    """差异详情"""
    rule_drg: str                    # 规则引擎 DRG 代码
    rule_drg_name: str               # 规则引擎 DRG 名称
    ml_drg: str                      # ML 模型 DRG 代码
    ml_drg_name: str                 # ML 模型 DRG 名称
    reason: str                       # 差异原因说明
    recommendation: RecommendationLevel  # 推荐等级
    recommendation_reason: str        # 推荐理由
    key_differences: List[str] = field(default_factory=list)  # 关键差异列表


@dataclass
class AlternativeSuggestion:
    """替代分组建议"""
    drg_code: str                    # 建议的 DRG 代码
    drg_name: str                    # 建议的 DRG 名称
    reason: str                      # 建议理由
    confidence: float                 # 建议置信度 0.0-1.0
    priority: int                     # 优先级（1 最高）


@dataclass
class GroupingExplanation:
    """分组解释完整结果"""
    case_id: str                     # 案例 ID
    final_drg: str                   # 最终推荐 DRG
    final_drg_name: str              # 最终推荐 DRG 名称
    confidence: float                # 置信度 0.0-1.0
    confidence_level: str             # 置信度等级
    grouping_reason: str             # 分组依据说明
    discrepancy_detail: Optional[DiscrepancyDetail] = None  # 差异详情
    alternative_suggestions: List[AlternativeSuggestion] = field(default_factory=list)  # 替代建议
    warnings: List[str] = field(default_factory=list)  # 警告信息
    human_review_suggestions: List[str] = field(default_factory=list)  # 人工复核建议

    def to_dict(self) -> Dict[str, Any]:
        return {
            "case_id": self.case_id,
            "final_drg": self.final_drg,
            "final_drg_name": self.final_drg_name,
            "confidence": self.confidence,
            "confidence_level": self.confidence_level,
            "grouping_reason": self.grouping_reason,
            "discrepancy_detail": {
                "rule_drg": self.discrepancy_detail.rule_drg,
                "rule_drg_name": self.discrepancy_detail.rule_drg_name,
                "ml_drg": self.discrepancy_detail.ml_drg,
                "ml_drg_name": self.discrepancy_detail.ml_drg_name,
                "reason": self.discrepancy_detail.reason,
                "recommendation": self.discrepancy_detail.recommendation.value,
                "recommendation_reason": self.discrepancy_detail.recommendation_reason,
                "key_differences": self.discrepancy_detail.key_differences,
            } if self.discrepancy_detail else None,
            "alternative_suggestions": [
                {
                    "drg_code": alt.drg_code,
                    "drg_name": alt.drg_name,
                    "reason": alt.reason,
                    "confidence": alt.confidence,
                    "priority": alt.priority,
                }
                for alt in self.alternative_suggestions
            ],
            "warnings": self.warnings,
            "human_review_suggestions": self.human_review_suggestions,
        }


class DRGExplainer:
    """DRG 分组差异解释器"""

    def __init__(self):
        """初始化解释器"""
        pass

    def explain_discrepancy(
        self,
        case: PatientCase,
        rule_result: DRGResult,
        ml_prediction: str,
        ml_confidence: Optional[GroupConfidence]
    ) -> DiscrepancyDetail:
        """
        解释规则引擎与 ML 模型之间的差异

        Args:
            case: 患者案例
            rule_result: 规则引擎分组结果
            ml_prediction: ML 模型预测的 DRG 代码
            ml_confidence: ML 模型置信度

        Returns:
            DiscrepancyDetail 差异详情
        """
        # 获取 DRG 名称（尝试从规则结果中推断或使用通用名称）
        ml_drg_name = self._infer_drg_name(ml_prediction)

        # 分析差异原因
        reason_parts = []
        key_differences = []

        # 1. 检查主要诊断是否匹配不同 MDC
        if rule_result.mdc_code and ml_prediction[:2] != rule_result.mdc_code[:2]:
            reason_parts.append(
                f"主要诊断 {case.main_diagnosis.code} 属于 MDC{rule_result.mdc_code[:1]}，"
                f"而 ML 模型可能基于不同的诊断分类"
            )
            key_differences.append("MDC 主诊断大类不同")

        # 2. 检查手术操作影响
        if case.procedures:
            main_proc = case.main_procedure
            if main_proc:
                reason_parts.append(
                    f"主要手术 {main_proc.code} ({main_proc.name}) "
                    f"在规则引擎中匹配到 {rule_result.adrg_code}，"
                    f"但 ML 模型可能未充分考虑手术因素"
                )
                key_differences.append("手术操作权重差异")

        # 3. 检查年龄、性别因素
        if case.demographics:
            demo = case.demographics
            if demo.age < 1 or demo.age > 80:
                reason_parts.append(
                    f"患者年龄 {'<1岁(新生儿)' if demo.age < 1 else f'{demo.age}岁(老年人)'} "
                    f"可能触发特殊的 DRG 修饰规则"
                )
                key_differences.append("年龄相关分组修饰差异")

        # 4. 检查备选分组
        if rule_result.alternative_groups:
            alt_codes = [alt.get("drg_code") for alt in rule_result.alternative_groups]
            if ml_prediction in alt_codes:
                reason_parts.append(
                    f"ML 预测的 {ml_prediction} 实际上在规则引擎的备选分组列表中，"
                    f"两种方法本质上有一定一致性"
                )
                key_differences.append("ML 预测与备选分组重叠")

        # 5. 检查置信度
        recommendation, recommendation_reason = self._evaluate_recommendation(
            rule_result, ml_prediction, ml_confidence
        )

        reason = "；".join(reason_parts) if reason_parts else "规则引擎与 ML 模型基于不同的推理路径得出不同结论"

        return DiscrepancyDetail(
            rule_drg=rule_result.drg_code,
            rule_drg_name=rule_result.drg_name,
            ml_drg=ml_prediction,
            ml_drg_name=ml_drg_name,
            reason=reason,
            recommendation=recommendation,
            recommendation_reason=recommendation_reason,
            key_differences=key_differences,
        )

    def explain_grouping_reason(
        self,
        case: PatientCase,
        result: DRGResult
    ) -> str:
        """
        解释分组依据

        Args:
            case: 患者案例
            result: 分组结果

        Returns:
            分组依据说明文本
        """
        reason_parts = []

        # 主要诊断
        main_diag = case.main_diagnosis
        if main_diag:
            reason_parts.append(
                f"主要诊断 {main_diag.code} ({main_diag.name}) "
                f"归属于 MDC{result.mdc_code}（{result.mdc_name}）"
            )

        # 手术操作
        if case.procedures:
            main_proc = case.main_procedure
            if main_proc:
                reason_parts.append(
                    f"主要手术 {main_proc.code} ({main_proc.name}) "
                    f"匹配到 ADRG{result.adrg_code}（{result.adrg_name}）"
                )
            reason_parts.append(f"共 {len(case.procedures)} 项手术/操作参与分组")
        else:
            reason_parts.append("无手术操作，按内科分组原则处理")

        # 人口学因素
        if case.demographics:
            demo = case.demographics
            factors = []
            if demo.age < 1:
                factors.append("新生儿")
            elif demo.age > 80:
                factors.append("老年人")
            if demo.gender:
                factors.append(f"性别：{demo.gender}")
            if factors:
                reason_parts.append("患者特征：" + "，".join(factors))

        # 备选分组说明
        if result.alternative_groups:
            alt_codes = [alt.get("drg_code") for alt in result.alternative_groups[:3]]
            reason_parts.append(
                f"存在 {len(result.alternative_groups)} 个备选分组：{', '.join(alt_codes)}，"
                f"主分组 {result.drg_code} 为最优匹配"
            )

        # 分组依据
        if result.grouping_basis:
            reason_parts.append(f"规则依据：{result.grouping_basis}")

        return "；".join(reason_parts)

    def suggest_alternative(
        self,
        case: PatientCase,
        rule_result: DRGResult,
        ml_prediction: Optional[str] = None
    ) -> List[AlternativeSuggestion]:
        """
        生成替代分组建议

        Args:
            case: 患者案例
            rule_result: 规则引擎分组结果
            ml_prediction: ML 模型预测（可选）

        Returns:
            替代分组建议列表，按优先级排序
        """
        suggestions = []

        # 1. 添加规则引擎的备选分组
        if rule_result.alternative_groups:
            for i, alt in enumerate(rule_result.alternative_groups[:3], 1):
                suggestions.append(AlternativeSuggestion(
                    drg_code=alt.get("drg_code", ""),
                    drg_name=alt.get("drg_name", ""),
                    reason=alt.get("reason", "规则引擎备选分组"),
                    confidence=0.7 - (i - 1) * 0.1,  # 递减置信度
                    priority=i,
                ))

        # 2. 添加 ML 预测作为备选（如果不等于规则引擎结果）
        if ml_prediction and ml_prediction != rule_result.drg_code:
            # 检查是否已在备选列表中
            if not any(s.drg_code == ml_prediction for s in suggestions):
                suggestions.append(AlternativeSuggestion(
                    drg_code=ml_prediction,
                    drg_name=self._infer_drg_name(ml_prediction),
                    reason="ML 模型预测结果",
                    confidence=0.65,
                    priority=len(suggestions) + 1,
                ))

        # 3. 基于患者特征的建议
        # 检查是否有年龄修饰
        if case.demographics:
            demo = case.demographics
            if demo.age < 1:
                # 新生儿分组变体
                alt = self._get_neonatal_variant(rule_result.drg_code)
                if alt and alt != rule_result.drg_code:
                    suggestions.append(AlternativeSuggestion(
                        drg_code=alt,
                        drg_name=f"{rule_result.drg_name}(新生儿变体)",
                        reason="新生儿年龄分组修饰",
                        confidence=0.6,
                        priority=len(suggestions) + 1,
                    ))
            elif demo.age > 80:
                # 老年人分组变体
                alt = self._get_elderly_variant(rule_result.drg_code)
                if alt and alt != rule_result.drg_code:
                    suggestions.append(AlternativeSuggestion(
                        drg_code=alt,
                        drg_name=f"{rule_result.drg_name}(老年变体)",
                        reason="老年年龄分组修饰",
                        confidence=0.6,
                        priority=len(suggestions) + 1,
                    ))

        # 按优先级排序
        suggestions.sort(key=lambda x: x.priority)

        # 只返回前 5 个建议
        return suggestions[:5]

    def generate_explanation(
        self,
        case: PatientCase,
        rule_result: DRGResult,
        ml_prediction: Optional[str] = None,
        ml_confidence: Optional[GroupConfidence] = None,
        hybrid_confidence: float = 0.0,
        is_consistent: bool = True
    ) -> GroupingExplanation:
        """
        生成完整的分组解释

        Args:
            case: 患者案例
            rule_result: 规则引擎分组结果
            ml_prediction: ML 模型预测（可选）
            ml_confidence: ML 置信度（可选）
            hybrid_confidence: 综合置信度
            is_consistent: 规则与 ML 是否一致

        Returns:
            GroupingExplanation 完整解释结果
        """
        warnings = []
        human_review_suggestions = []

        # 确定最终推荐 DRG
        if is_consistent or ml_prediction is None:
            final_drg = rule_result.drg_code
            final_drg_name = rule_result.drg_name
            confidence = hybrid_confidence if hybrid_confidence else 0.85
        else:
            # 规则与 ML 不一致，需要判断
            if ml_confidence and ml_confidence.confidence > 0.8:
                # ML 高置信度，优先考虑 ML
                final_drg = ml_prediction
                final_drg_name = self._infer_drg_name(ml_prediction)
                confidence = ml_confidence.confidence * 0.8
                warnings.append(f"ML 模型置信度较高（{ml_confidence.confidence:.1%}），优先采用 ML 预测")
            else:
                # 默认采用规则引擎结果
                final_drg = rule_result.drg_code
                final_drg_name = rule_result.drg_name
                confidence = hybrid_confidence if hybrid_confidence else 0.75
                if ml_confidence:
                    warnings.append(f"ML 模型置信度较低（{ml_confidence.confidence:.1%}），以规则引擎结果为准")

        # 置信度等级
        if confidence >= 0.85:
            confidence_level = "高"
        elif confidence >= 0.7:
            confidence_level = "较高"
        elif confidence >= 0.5:
            confidence_level = "中"
        else:
            confidence_level = "低"
            human_review_suggestions.append("置信度较低，建议人工复核确认分组")

        # 分组依据
        grouping_reason = self.explain_grouping_reason(case, rule_result)

        # 差异详情
        discrepancy_detail = None
        if not is_consistent and ml_prediction:
            discrepancy_detail = self.explain_discrepancy(
                case, rule_result, ml_prediction, ml_confidence
            )
            human_review_suggestions.append(
                f"规则引擎({rule_result.drg_code})与 ML({ml_prediction})结果不一致，"
                f"建议根据患者实际情况确认最终分组"
            )

        # 替代建议
        alternative_suggestions = self.suggest_alternative(
            case, rule_result, ml_prediction if not is_consistent else None
        )

        # 额外警告
        if rule_result.alternative_groups and len(rule_result.alternative_groups) > 2:
            warnings.append(
                f"存在 {len(rule_result.alternative_groups)} 个备选分组，分组存在一定不确定性"
            )

        # 检查 ICD 编码完整性
        if len(case.diagnoses) > 5:
            human_review_suggestions.append(
                f"患者有 {len(case.diagnoses)} 个诊断，建议确认主要诊断选择是否正确"
            )

        return GroupingExplanation(
            case_id=case.id,
            final_drg=final_drg,
            final_drg_name=final_drg_name,
            confidence=confidence,
            confidence_level=confidence_level,
            grouping_reason=grouping_reason,
            discrepancy_detail=discrepancy_detail,
            alternative_suggestions=alternative_suggestions,
            warnings=warnings,
            human_review_suggestions=human_review_suggestions,
        )

    def _infer_drg_name(self, drg_code: str) -> str:
        """
        根据 DRG 代码推断 DRG 名称

        Args:
            drg_code: DRG 代码

        Returns:
            DRG 名称
        """
        # 这是一个简化的推断，实际应用中应该从规则文件或数据库获取
        # 这里返回代码作为名称的一部分
        return f"DRG-{drg_code}"

    def _evaluate_recommendation(
        self,
        rule_result: DRGResult,
        ml_prediction: str,
        ml_confidence: Optional[GroupConfidence]
    ) -> Tuple[RecommendationLevel, str]:
        """
        评估推荐哪个分组结果

        Args:
            rule_result: 规则引擎结果
            ml_prediction: ML 预测
            ml_confidence: ML 置信度

        Returns:
            (推荐等级, 推荐理由)
        """
        # 检查 ML 置信度
        if ml_confidence is None:
            return (
                RecommendationLevel.MANUAL_REVIEW,
                "ML 模型未提供置信度，建议人工复核"
            )

        # ML 高置信度
        if ml_confidence.confidence >= 0.85:
            # 检查 ML 预测是否在备选分组中
            if rule_result.alternative_groups:
                alt_codes = [alt.get("drg_code") for alt in rule_result.alternative_groups]
                if ml_prediction in alt_codes:
                    return (
                        RecommendationLevel.MEDIUM,
                        f"ML 置信度高（{ml_confidence.confidence:.1%}），"
                        f"且在规则引擎备选分组中，建议优先考虑"
                    )
            return (
                RecommendationLevel.HIGH,
                f"ML 置信度高（{ml_confidence.confidence:.1%}），建议优先采用 ML 结果"
            )

        # ML 中等置信度
        if ml_confidence.confidence >= 0.6:
            return (
                RecommendationLevel.MANUAL_REVIEW,
                f"ML 置信度中等（{ml_confidence.confidence:.1%}），建议人工复核确认"
            )

        # ML 低置信度
        return (
            RecommendationLevel.LOW,
            f"ML 置信度较低（{ml_confidence.confidence:.1%}），建议以规则引擎结果为准"
        )

    def _get_neonatal_variant(self, drg_code: str) -> Optional[str]:
        """
        获取新生儿变体 DRG 代码

        Args:
            drg_code: 原始 DRG 代码

        Returns:
            新生儿变体 DRG 代码，如果没有则返回 None
        """
        # 简化的新生儿变体映射
        # 实际应用中应该从配置或规则文件获取
        if drg_code and len(drg_code) >= 4:
            prefix = drg_code[:2]
            suffix = drg_code[2:]
            return f"{prefix}N{suffix}"  # 例如 FJ19 -> FJN19
        return None

    def _get_elderly_variant(self, drg_code: str) -> Optional[str]:
        """
        获取老年人变体 DRG 代码

        Args:
            drg_code: 原始 DRG 代码

        Returns:
            老年人变体 DRG 代码，如果没有则返回 None
        """
        # 简化的老年人变体映射
        if drg_code and len(drg_code) >= 4:
            prefix = drg_code[:2]
            suffix = drg_code[2:]
            return f"{prefix}E{suffix}"  # 例如 FJ19 -> FJE19
        return None

    def generate_explanation_html(self, explanation: GroupingExplanation) -> str:
        """
        生成解释结果的 HTML 表示

        Args:
            explanation: 分组解释结果

        Returns:
            HTML 格式的解释
        """
        html_parts = []

        # 最终结果
        conf_pct = f"{explanation.confidence * 100:.1f}%"
        html_parts.append(f"""
            <div class="explanation-summary">
                <h4>推荐分组结果</h4>
                <div class="final-result">
                    <span class="drg-code">{explanation.final_drg}</span>
                    <span class="drg-name">{explanation.final_drg_name}</span>
                    <span class="confidence">{conf_pct} ({explanation.confidence_level})</span>
                </div>
            </div>
        """)

        # 差异详情
        if explanation.discrepancy_detail:
            d = explanation.discrepancy_detail
            rec_color = {
                RecommendationLevel.HIGH: "#27ae60",
                RecommendationLevel.MEDIUM: "#f39c12",
                RecommendationLevel.LOW: "#e74c3c",
                RecommendationLevel.MANUAL_REVIEW: "#9b59b6",
            }.get(d.recommendation, "#7f8c8d")

            html_parts.append(f"""
                <div class="discrepancy-detail">
                    <h4>差异分析</h4>
                    <table class="discrepancy-table">
                        <tr>
                            <th>规则引擎</th>
                            <td><code>{d.rule_drg}</code> {d.rule_drg_name}</td>
                        </tr>
                        <tr>
                            <th>ML 模型</th>
                            <td><code>{d.ml_drg}</code> {d.ml_drg_name}</td>
                        </tr>
                        <tr>
                            <th>差异原因</th>
                            <td>{d.reason}</td>
                        </tr>
                        <tr>
                            <th>关键差异</th>
                            <td>{', '.join(d.key_differences) if d.key_differences else '无'}</td>
                        </tr>
                        <tr>
                            <th>推荐等级</th>
                            <td style="color: {rec_color}; font-weight: bold;">
                                {d.recommendation.value}
                            </td>
                        </tr>
                        <tr>
                            <th>推荐理由</th>
                            <td>{d.recommendation_reason}</td>
                        </tr>
                    </table>
                </div>
            """)

        # 替代建议
        if explanation.alternative_suggestions:
            alt_rows = []
            for alt in explanation.alternative_suggestions:
                alt_rows.append(f"""
                    <tr>
                        <td><code>{alt.drg_code}</code></td>
                        <td>{alt.drg_name}</td>
                        <td>{alt.reason}</td>
                        <td>{alt.confidence:.1%}</td>
                    </tr>
                """)
            html_parts.append(f"""
                <div class="alternative-suggestions">
                    <h4>替代分组建议</h4>
                    <table class="alt-suggestions-table">
                        <thead>
                            <tr><th>DRG代码</th><th>DRG名称</th><th>建议理由</th><th>置信度</th></tr>
                        </thead>
                        <tbody>
                            {"".join(alt_rows)}
                        </tbody>
                    </table>
                </div>
            """)

        # 警告
        if explanation.warnings:
            warning_items = "".join(f"<li>{w}</li>" for w in explanation.warnings)
            html_parts.append(f"""
                <div class="warnings">
                    <h4>⚠️ 警告</h4>
                    <ul class="warning-list">
                        {warning_items}
                    </ul>
                </div>
            """)

        # 人工复核建议
        if explanation.human_review_suggestions:
            review_items = "".join(f"<li>{s}</li>" for s in explanation.human_review_suggestions)
            html_parts.append(f"""
                <div class="human-review">
                    <h4>📋 人工复核建议</h4>
                    <ul class="review-list">
                        {review_items}
                    </ul>
                </div>
            """)

        return "\n".join(html_parts)


def create_explainer() -> DRGExplainer:
    """
    创建解释器的便捷函数

    Returns:
        DRGExplainer 实例
    """
    return DRGExplainer()


if __name__ == "__main__":
    # 简单测试
    from pathlib import Path
    from src.models import Diagnosis, Procedure, Demographics

    # 创建测试案例
    case = PatientCase(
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

    # 规则引擎结果
    rule_result = DRGResult(
        drg_code="ES19",
        drg_name="呼吸系统其他手术",
        mdc_code="MDCE",
        mdc_name="呼吸系统疾病",
        adrg_code="ES19",
        adrg_name="呼吸系统其他手术",
        grouping_basis="主要诊断 J18.900 属于呼吸系统疾病，主要手术 31.7400 匹配 ADRG ES19",
        alternative_groups=[
            {"drg_code": "ES11", "drg_name": "呼吸系统主要手术", "reason": "手术级别更高"},
            {"drg_code": "EJ19", "drg_name": "感染性呼吸系统疾病", "reason": "考虑糖尿病合并感染"},
        ]
    )

    # 创建解释器
    explainer = create_explainer()

    # 测试 1：规则与 ML 一致
    print("=" * 60)
    print("测试 1：规则与 ML 一致")
    print("=" * 60)
    explanation = explainer.generate_explanation(
        case=case,
        rule_result=rule_result,
        ml_prediction="ES19",
        ml_confidence=GroupConfidence(
            confidence=0.85,
            model_used="xgboost",
            features={"main_diag": "J18.900", "procedure_count": 1},
            explanation="基于决策树模型的高置信度预测"
        ),
        hybrid_confidence=0.88,
        is_consistent=True,
    )
    print(f"最终 DRG: {explanation.final_drg} ({explanation.final_drg_name})")
    print(f"置信度: {explanation.confidence:.1%} ({explanation.confidence_level})")
    print(f"分组依据: {explanation.grouping_reason}")

    # 测试 2：规则与 ML 不一致
    print("\n" + "=" * 60)
    print("测试 2：规则与 ML 不一致")
    print("=" * 60)
    explanation2 = explainer.generate_explanation(
        case=case,
        rule_result=rule_result,
        ml_prediction="EJ19",
        ml_confidence=GroupConfidence(
            confidence=0.72,
            model_used="xgboost",
            features={"main_diag": "J18.900", "has_complication": True},
            explanation="考虑糖尿病并发症影响"
        ),
        hybrid_confidence=0.65,
        is_consistent=False,
    )
    print(f"最终 DRG: {explanation2.final_drg} ({explanation2.final_drg_name})")
    print(f"置信度: {explanation2.confidence:.1%} ({explanation2.confidence_level})")
    print(f"分组依据: {explanation2.grouping_reason}")
    if explanation2.discrepancy_detail:
        print(f"差异原因: {explanation2.discrepancy_detail.reason}")
        print(f"推荐等级: {explanation2.discrepancy_detail.recommendation.value}")
    print(f"人工复核建议: {explanation2.human_review_suggestions}")

    # 测试替代建议
    print("\n" + "=" * 60)
    print("测试替代建议")
    print("=" * 60)
    alternatives = explainer.suggest_alternative(case, rule_result, "EJ19")
    for alt in alternatives:
        print(f"  {alt.priority}. {alt.drg_code} ({alt.drg_name}) - {alt.reason} [{alt.confidence:.1%}]")

    print("\n" + "=" * 60)
    print("测试完成")
    print("=" * 60)