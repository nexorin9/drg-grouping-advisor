"""
DRG 分组辅助决策系统 - DRG 最终分组模块

整合 MDC 分类和 ADRG 分组逻辑，实现 DRG 最终分组。
根据 ADRG 分组和患者特征（年龄、新生儿、体重等），确定最终 DRG 组。
"""

from typing import List, Optional, Dict, Any, Tuple
from dataclasses import dataclass

from src.models import (
    PatientCase,
    DRGResult,
    ErrorResult,
    Diagnosis,
    Procedure,
    GroupConfidence,
)
from src.mdc_classifier import MDCClassifier
from src.adrg_engine import ADRGEngine, ADRGRule


@dataclass
class DRGGrouper:
    """DRG 分组器（整合 MDC 分类和 ADRG 分组）"""

    mdc_classifier: MDCClassifier
    adrg_engine: ADRGEngine

    def group(self, case: PatientCase) -> DRGResult | ErrorResult:
        """
        对患者案例进行 DRG 分组

        Args:
            case: 患者案例

        Returns:
            DRGResult 分组结果 或 ErrorResult 分组失败
        """
        # 步骤1：获取主要诊断
        main_diag = case.main_diagnosis
        if not main_diag:
            return ErrorResult(
                error_code="E001",
                error_message="缺少主要诊断，无法进行 DRG 分组",
                case_id=case.id,
                suggestion="请为患者添加主要诊断信息"
            )

        # 步骤2：MDC 分类
        mdc_code, mdc_name = self.mdc_classifier.classify_mdc(main_diag.code)
        if mdc_code == "MDCUnknown" or mdc_code == "":
            return ErrorResult(
                error_code="E002",
                error_message=f"无法确定 MDC 主诊断大类（诊断编码: {main_diag.code}）",
                case_id=case.id,
                suggestion="请检查诊断编码是否正确，或联系信息科确认编码映射表"
            )

        # 步骤3：查找匹配的 ADRG
        adrg_list = self.adrg_engine.find_adrg(case, mdc_code=mdc_code)
        if not adrg_list:
            # 尝试在所有规则中查找（不限 MDC）
            adrg_list = self.adrg_engine.find_adrg(case)

        if not adrg_list:
            return ErrorResult(
                error_code="E003",
                error_message=f"在 MDC {mdc_code} ({mdc_name}) 中未找到匹配的 ADRG 分组规则",
                case_id=case.id,
                suggestion="请检查主要诊断和手术操作编码是否正确，或联系信息科添加相关分组规则"
            )

        # 步骤4：选择最主要的 ADRG
        primary_adrg = adrg_list[0]

        # 步骤5：应用权重因素，确定最终 DRG
        final_drg_code, final_drg_name, grouping_basis = self._apply_weight_factors(
            case, primary_adrg, mdc_code, mdc_name, adrg_list
        )

        # 步骤6：构建备选分组列表
        alternative_groups = []
        for alt_adrg in adrg_list[1:5]:  # 最多5个备选
            alt_code, alt_name, _ = self._apply_weight_factors(
                case, alt_adrg, mdc_code, mdc_name, []
            )
            if alt_code != final_drg_code:
                alternative_groups.append({
                    "drg_code": alt_code,
                    "drg_name": alt_name,
                    "reason": f"ADRG {alt_adrg.adrg_code} 匹配，优先级次之"
                })

        # 步骤7：构建并返回结果
        result = DRGResult(
            drg_code=final_drg_code,
            drg_name=final_drg_name,
            mdc_code=mdc_code,
            mdc_name=mdc_name,
            adrg_code=primary_adrg.adrg_code,
            adrg_name=primary_adrg.adrg_name,
            grouping_basis=grouping_basis,
            alternative_groups=alternative_groups
        )

        return result

    def _apply_weight_factors(
        self,
        case: PatientCase,
        adrg: ADRGRule,
        mdc_code: str,
        mdc_name: str,
        all_matched_adrg: List[ADRGRule]
    ) -> Tuple[str, str, str]:
        """
        应用权重因素，确定最终 DRG 编码

        DRG 分组中，以下因素会影响最终分组：
        - 年龄（新生儿、婴幼儿、成人等）
        - 性别（如某些 DRG 有性别要求）
        - 并发症/合并症（CC/MCC）
        - 体重（新生儿体重）
        - 入院类型（普通、急诊、转诊）

        Args:
            case: 患者案例
            adrg: 匹配的 ADRG 规则
            mdc_code: MDC 代码
            mdc_name: MDC 名称
            all_matched_adrg: 所有匹配的 ADRG 列表

        Returns:
            (最终 DRG 编码, 最终 DRG 名称, 分组依据说明)
        """
        demographics = case.demographics
        base_code = adrg.adrg_code
        base_name = adrg.adrg_name
        basis_parts = []

        # 年龄因素
        age_suffix = ""
        if demographics:
            age = demographics.age
            if age < 28:  # 新生儿（<28天）
                age_suffix = "-N"
                basis_parts.append(f"年龄 {age} 岁（新生儿），分组至 DRG-{age_suffix}")
            elif age < 1:  # 婴儿（<1岁）
                age_suffix = "-I"
                basis_parts.append(f"年龄 {age} 岁（婴儿），分组至 DRG-{age_suffix}")
            elif age >= 70:  # 老年
                age_suffix = "-E"
                basis_parts.append(f"年龄 {age} 岁（老年人），分组至 DRG-{age_suffix}")

        # 性别因素
        gender_suffix = ""
        if demographics and demographics.gender:
            gender = demographics.gender.strip()
            if gender in ("男", "M"):
                gender_suffix = "-M"
                basis_parts.append("男性患者")
            elif gender in ("女", "F"):
                gender_suffix = "-F"
                basis_parts.append("女性患者")

        # 体重因素（新生儿）
        weight_suffix = ""
        if demographics and demographics.weight is not None and age < 28:
            weight = demographics.weight
            if weight < 1500:
                weight_suffix = "-VLBW"  # 极低出生体重
                basis_parts.append(f"出生体重 {weight}g（极低出生体重）")
            elif weight < 2500:
                weight_suffix = "-LBW"  # 低出生体重
                basis_parts.append(f"出生体重 {weight}g（低出生体重）")

        # 并发症/合并症因素（基于诊断列表中的非主要诊断数量）
        cc_suffix = ""
        if len(case.diagnoses) > 1:
            cc_count = len(case.diagnoses) - 1  # 排除主要诊断
            if cc_count >= 3:
                cc_suffix = "-MCC"
                basis_parts.append(f"存在 {cc_count} 个合并症/并发症（严重）")
            elif cc_count >= 1:
                cc_suffix = "-CC"
                basis_parts.append(f"存在 {cc_count} 个合并症/并发症")

        # 构建最终 DRG 编码
        # 实际 DRG 编码规则：ADRG + 年龄/性别/体重/CC 修饰符
        final_code = base_code
        modifiers = age_suffix + gender_suffix + weight_suffix + cc_suffix
        if modifiers:
            final_code = f"{base_code}{modifiers}"

        final_name = base_name
        if modifiers:
            modifier_desc = {
                "-N": "新生儿",
                "-I": "婴儿",
                "-E": "老年人",
                "-M": "男性",
                "-F": "女性",
                "-VLBW": "极低出生体重儿",
                "-LBW": "低出生体重儿",
                "-MCC": "严重合并症",
                "-CC": "合并症"
            }
            suffix_descs = []
            for mod in ["-VLBW", "-LBW", "-MCC", "-CC", "-N", "-I", "-E", "-M", "-F"]:
                if mod in modifiers:
                    suffix_descs.append(modifier_desc.get(mod, mod))
            if suffix_descs:
                final_name = f"{base_name}（{'、'.join(suffix_descs)}）"

        # 构建分组依据说明
        if not basis_parts:
            basis_parts.append(f"ADRG {adrg.adrg_code} 匹配")
            basis_parts.append(f"MDC 分类：{mdc_code} ({mdc_name})")

        grouping_basis = "；".join(basis_parts)

        return final_code, final_name, grouping_basis

    def group_batch(
        self, cases: List[PatientCase]
    ) -> List[DRGResult | ErrorResult]:
        """
        批量分组

        Args:
            cases: 患者案例列表

        Returns:
            分组结果列表
        """
        results = []
        for case in cases:
            results.append(self.group(case))
        return results

    def get_confidence(self, case: PatientCase, result: DRGResult) -> GroupConfidence:
        """
        评估分组结果的置信度

        基于以下因素评估：
        - 匹配的规则数量
        - 是否有备选分组
        - 患者特征完整性
        """
        # 基础置信度
        confidence = 0.85

        # 调整因素
        if result.alternative_groups:
            # 有备选分组，降低置信度
            confidence -= 0.05 * len(result.alternative_groups)

        if case.demographics:
            # 有人口统计学信息，提高置信度
            confidence += 0.05
            if case.demographics.weight is not None:
                confidence += 0.05

        # 诊断数量影响
        if len(case.diagnoses) > 1:
            confidence += 0.03
        if len(case.diagnoses) > 5:
            confidence += 0.02

        # 确保置信度在有效范围内
        confidence = max(0.5, min(1.0, confidence))

        # 生成解释
        explanation_parts = []
        if result.alternative_groups:
            explanation_parts.append(f"存在 {len(result.alternative_groups)} 个备选分组，建议人工复核")
        if case.demographics and case.demographics.age < 1:
            explanation_parts.append("婴幼儿患者分组可能因年龄因素有差异")
        if len(case.diagnoses) > 3:
            explanation_parts.append("多诊断患者分组需考虑合并症影响")

        if not explanation_parts:
            explanation_parts.append("分组规则匹配度高，置信度良好")

        return GroupConfidence(
            confidence=confidence,
            model_used="rule_engine",
            features={
                "has_alternatives": len(result.alternative_groups) > 0,
                "has_demographics": case.demographics is not None,
                "diagnosis_count": len(case.diagnoses),
                "procedure_count": len(case.procedures),
            },
            explanation="；".join(explanation_parts)
        )


def create_drg_grouper(
    rules_dir: Optional[str] = None,
    mdc_rules_file: Optional[str] = None
) -> DRGGrouper:
    """
    创建 DRG 分组器

    Args:
        rules_dir: ADRG 规则文件目录
        mdc_rules_file: MDC 规则文件（YAML/JSON），可选

    Returns:
        DRGGrouper 实例
    """
    mdc_classifier = MDCClassifier()
    if mdc_rules_file:
        mdc_classifier.load_from_file(mdc_rules_file)

    adrg_engine = ADRGEngine(rules_dir)
    adrg_engine.load_rules()

    return DRGGrouper(mdc_classifier=mdc_classifier, adrg_engine=adrg_engine)


# 便捷函数
def group_patient(case: PatientCase, rules_dir: Optional[str] = None) -> DRGResult | ErrorResult:
    """对单个患者案例进行分组"""
    grouper = create_drg_grouper(rules_dir)
    return grouper.group(case)


if __name__ == "__main__":
    # 简单测试
    from src.models import Diagnosis, Procedure, Demographics
    from pathlib import Path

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

    # 创建分组器
    rules_dir = Path("rules")
    grouper = create_drg_grouper(str(rules_dir) if rules_dir.exists() else None)

    print("=" * 60)
    print("DRG 分组测试")
    print("=" * 60)

    for case in [case1, case2, case3]:
        print(f"\n患者案例: {case.id}")
        print(f"  主要诊断: {case.main_diagnosis}")
        print(f"  主要手术: {case.main_procedure}")
        print(f"  人口统计: {case.demographics}")

        result = grouper.group(case)

        if isinstance(result, ErrorResult):
            print(f"  ❌ 分组失败: {result.error_code} - {result.error_message}")
            print(f"     建议: {result.suggestion}")
        else:
            print(f"  ✅ DRG 分组结果: {result.drg_code} - {result.drg_name}")
            print(f"     MDC: {result.mdc_code} ({result.mdc_name})")
            print(f"     ADRG: {result.adrg_code} ({result.adrg_name})")
            print(f"     分组依据: {result.grouping_basis}")
            if result.alternative_groups:
                print(f"     备选分组: {result.alternative_groups}")

            confidence = grouper.get_confidence(case, result)
            print(f"     置信度: {confidence.confidence:.1%} ({confidence.model_used})")
            print(f"     说明: {confidence.explanation}")

    print("\n" + "=" * 60)
