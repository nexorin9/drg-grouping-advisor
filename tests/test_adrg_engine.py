"""
DRG 分组辅助决策系统 - ADRG 规则引擎单元测试
"""

import pytest
import sys
from pathlib import Path

# 添加 src 目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.adrg_engine import (
    ADRGRule,
    ADRGRuleLoader,
    ADRGRuleMatcher,
    ADRGEngine,
    create_adrg_engine,
)
from src.models import PatientCase, Diagnosis, Procedure, Demographics


def create_test_case(
    diag_code="J18.900",
    diag_name="肺炎",
    proc_code="31.7400",
    proc_name="气管插管",
    age=65,
    gender="男"
):
    """创建测试用患者案例"""
    return PatientCase(
        id="TEST001",
        diagnoses=[Diagnosis(code=diag_code, name=diag_name, is_main=True)],
        procedures=[Procedure(code=proc_code, name=proc_name, timing="primary")],
        demographics=Demographics(age=age, gender=gender)
    )


class TestADRGRule:
    """ADRGRule 类测试"""

    def test_create_rule(self):
        rule = ADRGRule(
            adrg_code="FJ19",
            adrg_name="消化系统其他手术",
            mdc_code="FJ"
        )
        assert rule.adrg_code == "FJ19"
        assert rule.adrg_name == "消化系统其他手术"
        assert rule.mdc_code == "FJ"
        assert rule.priority == 0
        assert rule.is_exclusive is False

    def test_rule_repr(self):
        rule = ADRGRule(adrg_code="FJ19", adrg_name="消化系统其他手术", mdc_code="FJ")
        repr_str = repr(rule)
        assert "FJ19" in repr_str
        assert "消化系统其他手术" in repr_str

    def test_rule_to_dict(self):
        rule = ADRGRule(
            adrg_code="FJ19",
            adrg_name="消化系统其他手术",
            mdc_code="FJ",
            priority=1,
            is_exclusive=True,
            diagnosis_prefixes=["K25", "K26", "K27"],
            procedure_prefixes=["45.4"]
        )
        result = rule.to_dict()
        assert result["adrg_code"] == "FJ19"
        assert result["priority"] == 1
        assert result["is_exclusive"] is True
        assert "K25" in result["diagnosis_prefixes"]
        assert "45.4" in result["procedure_prefixes"]

    def test_rule_from_dict(self):
        data = {
            "adrg_code": "FJ19",
            "adrg_name": "消化系统其他手术",
            "mdc_code": "FJ",
            "priority": 2,
            "diagnosis_prefixes": ["K30"]
        }
        rule = ADRGRule.from_dict(data)
        assert rule.adrg_code == "FJ19"
        assert rule.priority == 2
        assert "K30" in rule.diagnosis_prefixes

    def test_rule_with_conditions(self):
        rule = ADRGRule(
            adrg_code="OB19",
            adrg_name="阴道分娩",
            mdc_code="OB",
            require_procedure=False,
            require_diagnosis=True,
            age_min=10,
            age_max=50,
            gender="女"
        )
        assert rule.require_procedure is False
        assert rule.require_diagnosis is True
        assert rule.age_min == 10
        assert rule.age_max == 50
        assert rule.gender == "女"


class TestADRGRuleLoader:
    """ADRGRuleLoader 类测试"""

    def test_create_loader(self):
        loader = ADRGRuleLoader()
        assert loader.rules_dir == Path("rules")
        assert loader.all_rules == []

    def test_add_rule(self):
        loader = ADRGRuleLoader()
        rule = ADRGRule(adrg_code="TEST01", adrg_name="测试规则", mdc_code="TA")
        loader.add_rule(rule)
        assert len(loader.all_rules) == 1
        assert loader.all_rules[0].adrg_code == "TEST01"

    def test_remove_rule(self):
        loader = ADRGRuleLoader()
        rule1 = ADRGRule(adrg_code="TEST01", adrg_name="测试规则1", mdc_code="TA")
        rule2 = ADRGRule(adrg_code="TEST02", adrg_name="测试规则2", mdc_code="TA")
        loader.add_rule(rule1)
        loader.add_rule(rule2)
        assert len(loader.all_rules) == 2

        loader.remove_rule("TEST01")
        assert len(loader.all_rules) == 1
        assert loader.all_rules[0].adrg_code == "TEST02"

    def test_get_rules_for_mdc(self):
        loader = ADRGRuleLoader()
        rule1 = ADRGRule(adrg_code="TEST01", adrg_name="测试规则1", mdc_code="TA")
        rule2 = ADRGRule(adrg_code="TEST02", adrg_name="测试规则2", mdc_code="TA")
        rule3 = ADRGRule(adrg_code="TEST03", adrg_name="测试规则3", mdc_code="TB")
        loader.add_rule(rule1)
        loader.add_rule(rule2)
        loader.add_rule(rule3)

        rules_for_ta = loader.get_rules_for_mdc("TA")
        assert len(rules_for_ta) == 2
        rules_for_tb = loader.get_rules_for_mdc("TB")
        assert len(rules_for_tb) == 1
        rules_for_tc = loader.get_rules_for_mdc("TC")
        assert len(rules_for_tc) == 0


class TestADRGRuleMatcher:
    """ADRGRuleMatcher 类测试"""

    def test_code_matches_exact(self):
        """测试精确匹配"""
        matcher = ADRGRuleMatcher()
        assert matcher._code_matches("J18.900", "J18.900") is True
        assert matcher._code_matches("J18.900", "J18.901") is False

    def test_code_matches_prefix(self):
        """测试前缀匹配"""
        matcher = ADRGRuleMatcher()
        assert matcher._code_matches("J18.900", "J18") is True
        assert matcher._code_matches("J18.901", "J18") is True
        assert matcher._code_matches("J19.900", "J18") is False

    def test_code_matches_wildcard(self):
        """测试通配符匹配"""
        matcher = ADRGRuleMatcher()
        assert matcher._code_matches("J18.900", "J18.*") is True
        assert matcher._code_matches("J18.901", "J18.9*") is True
        assert matcher._code_matches("J18.901", "J18.*") is True
        assert matcher._code_matches("J19.900", "J18.*") is False

    def test_code_matches_regex(self):
        """测试正则匹配"""
        matcher = ADRGRuleMatcher()
        assert matcher._code_matches("J18.900", "/r:J18\\..+") is True
        assert matcher._code_matches("J18.901", "/r:J18\\..+") is True
        assert matcher._code_matches("J19.900", "/r:J18\\..+") is False

    def test_code_matches_empty(self):
        """测试空编码匹配"""
        matcher = ADRGRuleMatcher()
        assert matcher._code_matches("", "J18") is False
        assert matcher._code_matches("J18.900", "") is False

    def test_match_rule_basic(self):
        """测试基本规则匹配"""
        matcher = ADRGRuleMatcher()
        rule = ADRGRule(
            adrg_code="ES19",
            adrg_name="呼吸系统其他手术",
            mdc_code="ES",
            diagnosis_prefixes=["J18", "J19"]
        )
        case = create_test_case(diag_code="J18.900")
        is_match, reason = matcher.match_rule(case, rule)
        assert is_match is True
        assert reason == ""

    def test_match_rule_exclude_diagnosis(self):
        """测试排除诊断条件 - 只检查主要诊断是否在排除列表中"""
        matcher = ADRGRuleMatcher()
        rule = ADRGRule(
            adrg_code="OB19",
            adrg_name="阴道分娩",
            mdc_code="OB",
            diagnosis_exclude=["O03"]
        )
        # 案例主要诊断是 O80（不在排除列表），O03 是次要诊断
        # 代码只检查 main_diag 是否在排除列表，所以这个案例会匹配
        case = PatientCase(
            id="TEST001",
            diagnoses=[
                Diagnosis(code="O80.000", name="足月分娩", is_main=True),
                Diagnosis(code="O03.900", name="流产", is_main=False)
            ]
        )
        is_match, reason = matcher.match_rule(case, rule)
        # 主要诊断 O80.000 不在排除列表中，所以会匹配
        assert is_match is True

        # 测试主要诊断在排除列表的情况
        case2 = PatientCase(
            id="TEST002",
            diagnoses=[
                Diagnosis(code="O03.900", name="流产", is_main=True)
            ]
        )
        is_match2, reason2 = matcher.match_rule(case2, rule)
        assert is_match2 is False
        assert "O03" in reason2

    def test_match_rule_require_procedure(self):
        """测试必须手术条件"""
        matcher = ADRGRuleMatcher()
        rule = ADRGRule(
            adrg_code="FJ19",
            adrg_name="消化系统其他手术",
            mdc_code="FJ",
            require_procedure=True
        )
        # 有手术
        case1 = create_test_case()
        is_match, reason = matcher.match_rule(case1, rule)
        assert is_match is True
        # 无手术
        case2 = PatientCase(
            id="TEST002",
            diagnoses=[Diagnosis(code="K35.900", name="阑尾炎", is_main=True)],
            procedures=[]
        )
        is_match, reason = matcher.match_rule(case2, rule)
        assert is_match is False
        assert "手术" in reason

    def test_match_rule_age_condition(self):
        """测试年龄条件"""
        matcher = ADRGRuleMatcher()
        rule = ADRGRule(
            adrg_code="OB19",
            adrg_name="阴道分娩",
            mdc_code="OB",
            age_min=10,
            age_max=50
        )
        # 正常年龄
        case1 = create_test_case(diag_code="O80.000", age=28)
        is_match, reason = matcher.match_rule(case1, rule)
        assert is_match is True
        # 年龄太小
        case2 = create_test_case(diag_code="O80.000", age=5)
        is_match, reason = matcher.match_rule(case2, rule)
        assert is_match is False
        assert "年龄" in reason
        # 年龄太大
        case3 = create_test_case(diag_code="O80.000", age=60)
        is_match, reason = matcher.match_rule(case3, rule)
        assert is_match is False
        assert "年龄" in reason

    def test_match_rule_gender_condition(self):
        """测试性别条件"""
        matcher = ADRGRuleMatcher()
        rule = ADRGRule(
            adrg_code="OB19",
            adrg_name="阴道分娩",
            mdc_code="OB",
            gender="女"
        )
        # 女性
        case1 = create_test_case(diag_code="O80.000", age=28, gender="女")
        is_match, reason = matcher.match_rule(case1, rule)
        assert is_match is True
        # 男性
        case2 = create_test_case(diag_code="O80.000", age=28, gender="男")
        is_match, reason = matcher.match_rule(case2, rule)
        assert is_match is False
        assert "性别" in reason

    def test_find_adrg(self):
        """测试查找匹配的 ADRG"""
        matcher = ADRGRuleMatcher()
        rules = [
            ADRGRule(adrg_code="ES19", adrg_name="呼吸系统其他手术", mdc_code="ES",
                     diagnosis_prefixes=["J18"], priority=1),
            ADRGRule(adrg_code="EJ19", adrg_name="呼吸系统其他手术伴合并症", mdc_code="EJ",
                     diagnosis_prefixes=["J18"], priority=2),
            ADRGRule(adrg_code="FK19", adrg_name="消化系统手术", mdc_code="FK",
                     diagnosis_prefixes=["K35"], priority=1),
        ]
        matcher._rules = rules

        # 匹配 ES19 和 EJ19（同一个诊断前缀）
        case = create_test_case(diag_code="J18.900")
        matched = matcher.find_adrg(case)
        assert len(matched) == 2
        adrg_codes = [r.adrg_code for r, _ in matched]
        assert "ES19" in adrg_codes
        assert "EJ19" in adrg_codes

    def test_find_adrg_exclusive_rule(self):
        """测试互斥规则"""
        matcher = ADRGRuleMatcher()
        rules = [
            ADRGRule(adrg_code="ES19", adrg_name="呼吸系统其他手术", mdc_code="ES",
                     diagnosis_prefixes=["J18"], priority=1, is_exclusive=True),
            ADRGRule(adrg_code="EJ19", adrg_name="呼吸系统其他手术伴合并症", mdc_code="EJ",
                     diagnosis_prefixes=["J18"], priority=2),
        ]
        matcher._rules = rules

        case = create_test_case(diag_code="J18.900")
        matched = matcher.find_adrg(case)
        # 应该只返回互斥规则
        assert len(matched) == 1
        assert matched[0][0].adrg_code == "ES19"


class TestADRGEngine:
    """ADRGEngine 类测试"""

    def test_create_engine(self):
        """测试创建引擎"""
        engine = ADRGEngine()
        assert engine.rule_loader is not None
        assert engine.matcher is not None

    def test_load_rules_from_directory_empty(self):
        """测试加载空目录"""
        engine = ADRGEngine(Path("nonexistent_dir"))
        count = engine.load_rules()
        assert count == 0

    def test_find_adrg(self):
        """测试查找 ADRG"""
        engine = ADRGEngine()
        # 不加载规则，应该返回空
        matched = engine.find_adrg(create_test_case())
        assert matched == []

    def test_get_primary_adrg(self):
        """测试获取主要 ADRG"""
        engine = ADRGEngine()
        primary = engine.get_primary_adrg(create_test_case())
        assert primary is None

    def test_add_custom_rule(self):
        """测试添加自定义规则"""
        engine = ADRGEngine()
        rule = ADRGRule(
            adrg_code="TEST01",
            adrg_name="测试规则",
            mdc_code="TT",
            diagnosis_prefixes=["X00"]
        )
        engine.add_custom_rule(rule)
        # 现在应该能匹配到
        case = create_test_case(diag_code="X00.000", diag_name="测试诊断")
        matched = engine.find_adrg(case)
        assert len(matched) == 1
        assert matched[0].adrg_code == "TEST01"

    def test_get_all_adrg_codes(self):
        """测试获取所有 ADRG 代码"""
        engine = ADRGEngine()
        codes = engine.get_all_adrg_codes()
        assert isinstance(codes, set)

    def test_get_rules_by_code(self):
        """测试按代码获取规则"""
        engine = ADRGEngine()
        rule = ADRGRule(adrg_code="TEST01", adrg_name="测试规则", mdc_code="TT")
        engine.add_custom_rule(rule)
        rules = engine.get_rules_by_code("TEST01")
        assert len(rules) == 1
        rules = engine.get_rules_by_code("NOTEXIST")
        assert len(rules) == 0


class TestCreateAdrgEngine:
    """create_adrg_engine 便捷函数测试"""

    def test_create_adrg_engine_function(self):
        """测试便捷函数"""
        engine = create_adrg_engine()
        assert engine is not None
        assert isinstance(engine, ADRGEngine)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
