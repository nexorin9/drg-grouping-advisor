"""
DRG 分组辅助决策系统 - ML 预测器单元测试
"""

import pytest
import sys
import numpy as np
from pathlib import Path

# 添加 src 目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ml_predictor import (
    FeatureEngine,
    DRGMLPredictor,
    train_from_csv,
    prepare_training_data,
)
from src.models import PatientCase, Diagnosis, Procedure, Demographics, GroupConfidence, DRGResult


def create_test_case(
    diag_codes=None,
    proc_codes=None,
    age=65,
    gender="男",
    weight=None,
    admission_type="普通"
):
    """创建测试用患者案例"""
    if diag_codes is None:
        diag_codes = ["J18.900"]
    if proc_codes is None:
        proc_codes = ["31.7400"]

    diagnoses = [
        Diagnosis(code=code, name=f"诊断{code}", is_main=(i == 0))
        for i, code in enumerate(diag_codes)
    ]
    procedures = [
        Procedure(code=code, name=f"手术{code}", timing="primary")
        for code in proc_codes
    ]
    demographics = Demographics(
        age=age,
        gender=gender,
        weight=weight,
        admission_type=admission_type
    )
    return PatientCase(
        id=f"TEST{len(diag_codes)}",
        diagnoses=diagnoses,
        procedures=procedures,
        demographics=demographics
    )


def create_training_data():
    """创建用于训练的测试数据"""
    cases = [
        create_test_case(diag_codes=["J18.900"], proc_codes=["31.7400"], age=65, gender="男"),
        create_test_case(diag_codes=["J18.901"], proc_codes=["31.7401"], age=70, gender="女"),
        create_test_case(diag_codes=["J18.902"], proc_codes=["31.7402"], age=55, gender="男"),
        create_test_case(diag_codes=["I21.900"], proc_codes=["36.0700"], age=60, gender="男"),
        create_test_case(diag_codes=["I21.901"], proc_codes=["36.0701"], age=72, gender="女"),
        create_test_case(diag_codes=["I21.902"], proc_codes=["36.0702"], age=65, gender="男"),
        create_test_case(diag_codes=["K35.900"], proc_codes=["47.0900"], age=45, gender="男"),
        create_test_case(diag_codes=["K35.901"], proc_codes=["47.0901"], age=38, gender="女"),
        create_test_case(diag_codes=["K35.902"], proc_codes=["47.0902"], age=52, gender="男"),
        create_test_case(diag_codes=["O80.000"], proc_codes=[], age=28, gender="女"),
        create_test_case(diag_codes=["O80.100"], proc_codes=[], age=30, gender="女"),
        create_test_case(diag_codes=["O80.200"], proc_codes=[], age=25, gender="女"),
    ]
    labels = [
        "ES19", "ES19", "ES19",
        "HB19", "HB19", "HB19",
        "FJ19", "FJ19", "FJ19",
        "OB19", "OB19", "OB19",
    ]
    return cases, labels


class TestFeatureEngine:
    """FeatureEngine 类测试"""

    def test_create_feature_engine(self):
        """测试创建特征引擎"""
        engine = FeatureEngine()
        assert engine is not None
        assert engine._fitted is False

    def test_get_icd10_prefix(self):
        """测试 ICD-10 编码前缀提取"""
        assert FeatureEngine._get_icd10_prefix("J18.900") == "J18"
        assert FeatureEngine._get_icd10_prefix("I21.900") == "I21"
        assert FeatureEngine._get_icd10_prefix("E11.900") == "E11"
        assert FeatureEngine._get_icd10_prefix("J18900") == "J18"

    def test_get_icd9cm3_prefix(self):
        """测试 ICD-9-CM-3 编码前缀提取"""
        assert FeatureEngine._get_icd9cm3_prefix("31.7400") == "317"
        assert FeatureEngine._get_icd9cm3_prefix("36.0700") == "360"
        assert FeatureEngine._get_icd9cm3_prefix("47.0900") == "470"

    def test_fit_and_transform(self):
        """测试拟合和转换"""
        cases, labels = create_training_data()
        engine = FeatureEngine()
        engine.fit(cases, labels)
        assert engine._fitted is True
        assert len(engine.all_diagnosis_codes) > 0
        assert len(engine.all_procedure_codes) > 0

    def test_transform_before_fit(self):
        """测试未拟合时转换应该失败"""
        engine = FeatureEngine()
        cases = [create_test_case()]
        with pytest.raises(ValueError, match="must be fitted"):
            engine.transform(cases)

    def test_transform_output_shape(self):
        """测试转换输出形状"""
        cases, labels = create_training_data()
        engine = FeatureEngine()
        engine.fit(cases, labels)
        X = engine.transform(cases)
        assert X.shape[0] == len(cases)
        assert X.shape[1] > 0  # 应该有特征

    def test_transform_returns_numpy_array(self):
        """测试转换返回 numpy 数组"""
        cases, labels = create_training_data()
        engine = FeatureEngine()
        engine.fit(cases, labels)
        X = engine.transform(cases)
        assert isinstance(X, np.ndarray)


class TestDRGMLPredictor:
    """DRGMLPredictor 类测试"""

    def test_create_predictor(self):
        """测试创建预测器"""
        predictor = DRGMLPredictor()
        assert predictor is not None
        assert predictor._fitted is False
        assert predictor.model_type == "decision_tree"

    def test_create_predictor_xgboost_type(self):
        """测试创建 XGBoost 类型预测器"""
        predictor = DRGMLPredictor(model_type="xgboost")
        assert predictor.model_type == "xgboost"

    def test_train_insufficient_data(self):
        """测试训练数据不足"""
        predictor = DRGMLPredictor()
        cases = [create_test_case()]
        labels = ["ES19"]
        with pytest.raises(ValueError, match="至少需要 10 条"):
            predictor.train(cases, labels)

    def test_train_dimension_mismatch(self):
        """测试训练数据维度不匹配"""
        predictor = DRGMLPredictor()
        cases = [create_test_case(), create_test_case()]
        labels = ["ES19"]  # 不匹配
        with pytest.raises(ValueError, match="长度必须一致"):
            predictor.train(cases, labels)

    def test_train_decision_tree(self):
        """测试决策树训练"""
        cases, labels = create_training_data()
        predictor = DRGMLPredictor(model_type="decision_tree")
        result = predictor.train(cases, labels, max_depth=5)
        assert result["model_type"] == "decision_tree"
        assert result["n_samples"] == len(cases)
        assert result["train_accuracy"] >= 0.0

    def test_predict_before_training(self):
        """测试未训练时预测应该失败"""
        predictor = DRGMLPredictor()
        case = create_test_case()
        with pytest.raises(ValueError, match="模型未训练"):
            predictor.predict(case)

    def test_predict_after_training(self):
        """测试训练后预测"""
        cases, labels = create_training_data()
        predictor = DRGMLPredictor()
        predictor.train(cases, labels)

        # 预测一个新案例
        new_case = create_test_case(diag_codes=["J18.900"], proc_codes=["31.7400"], age=65)
        drg_code, confidence = predictor.predict(new_case)
        assert drg_code is not None
        assert isinstance(confidence, GroupConfidence)
        assert 0.0 <= confidence.confidence <= 1.0

    def test_predict_proba(self):
        """测试批量预测概率"""
        cases, labels = create_training_data()
        predictor = DRGMLPredictor()
        predictor.train(cases, labels)

        probs = predictor.predict_proba(cases[:3])
        assert probs.shape[0] == 3
        assert probs.shape[1] == len(predictor._classes)

    def test_cross_validate(self):
        """测试交叉验证"""
        cases, labels = create_training_data()
        predictor = DRGMLPredictor()
        # 先训练模型
        predictor.train(cases, labels)
        # 然后进行交叉验证
        result = predictor.cross_validate(cases, labels, cv=3)
        assert "cv_scores" in result
        assert len(result["cv_scores"]) == 3
        assert all(0.0 <= s <= 1.0 for s in result["cv_scores"])

    def test_get_feature_importance(self):
        """测试特征重要性"""
        cases, labels = create_training_data()
        predictor = DRGMLPredictor()
        predictor.train(cases, labels)
        importance = predictor.get_feature_importance()
        assert len(importance) > 0
        # 特征重要性是 dict，值应该是非负数
        assert all(v >= 0 for v in importance.values())

    def test_save_and_load_model(self, tmp_path):
        """测试模型保存和加载"""
        cases, labels = create_training_data()
        predictor = DRGMLPredictor()
        predictor.train(cases, labels)

        # 保存模型
        model_path = tmp_path / "test_model.joblib"
        predictor.save_model(str(model_path))
        assert model_path.exists()

        # 加载模型
        new_predictor = DRGMLPredictor()
        new_predictor.load_model(str(model_path))
        assert new_predictor._fitted is True

        # 使用加载的模型预测
        case = create_test_case()
        drg_code, confidence = new_predictor.predict(case)
        assert drg_code is not None


class TestTrainingDataFunctions:
    """训练数据处理函数测试"""

    def test_prepare_training_data_with_cases_and_results(self):
        """测试 prepare_training_data 函数（使用 cases 和 drg_results）"""
        cases, labels = create_training_data()
        # 将 labels 转换为 DRGResult 列表
        drg_results = [
            DRGResult(
                drg_code=label,
                drg_name="测试",
                mdc_code="MDC",
                mdc_name="测试",
                adrg_code="TEST"
            )
            for label in labels
        ]
        valid_cases, valid_labels = prepare_training_data(cases, drg_results)
        assert len(valid_cases) == len(cases)
        assert len(valid_labels) == len(labels)

    def test_prepare_training_data_length_mismatch(self):
        """测试 prepare_training_data 长度不匹配"""
        cases, labels = create_training_data()
        # 故意减少 drg_results 的数量
        drg_results = labels[:5]  # 只有5个结果，但有12个案例
        with pytest.raises(ValueError, match="长度必须一致"):
            prepare_training_data(cases, drg_results)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
