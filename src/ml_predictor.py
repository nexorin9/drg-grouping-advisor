"""
DRG 分组辅助决策系统 - ML 辅助分组模块

基于历史已分组数据，训练机器学习模型预测 DRG 分组。
模型作为规则引擎的补充，提供置信度评估。
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Any, Optional, Tuple
import joblib
import os

from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction import DictVectorizer

# 尝试导入 xgboost，如果不可用则给出警告
try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

from .models import PatientCase, Diagnosis, Procedure, DRGResult, GroupConfidence


class FeatureEngine:
    """特征工程：将从 PatientCase 中提取特征用于 ML 模型"""

    def __init__(self):
        self.diagnosis_encoder = LabelEncoder()
        self.procedure_encoder = LabelEncoder()
        self.all_diagnosis_codes: List[str] = []
        self.all_procedure_codes: List[str] = []
        self._fitted = False

    def fit(self, cases: List["PatientCase"], labels: List[str]):
        """
        拟合特征编码器

        Args:
            cases: 患者案例列表
            labels: 对应的 DRG 分组标签
        """
        # 收集所有诊断编码（取前3位 ICD-10 分类码）
        diag_codes = set()
        for case in cases:
            for diag in case.diagnoses:
                code_prefix = self._get_icd10_prefix(diag.code)
                diag_codes.add(code_prefix)
        self.all_diagnosis_codes = sorted(list(diag_codes))

        # 收集所有手术编码（取前3位 ICD-9-CM-3 分类码）
        proc_codes = set()
        for case in cases:
            for proc in case.procedures:
                code_prefix = self._get_icd9cm3_prefix(proc.code)
                proc_codes.add(code_prefix)
        self.all_procedure_codes = sorted(list(proc_codes))

        # 拟合编码器
        self.diagnosis_encoder.fit(self.all_diagnosis_codes + ["UNKNOWN_DIAG"])
        self.procedure_encoder.fit(self.all_procedure_codes + ["UNKNOWN_PROC"])

        self._fitted = True
        return self

    def transform(self, cases: List["PatientCase"]) -> np.ndarray:
        """将 PatientCase 列表转换为特征矩阵"""
        if not self._fitted:
            raise ValueError("FeatureEngine must be fitted before transform")

        features = []
        for case in cases:
            feature_dict = self._extract_features(case)
            features.append(feature_dict)

        # 使用 DictVectorizer 进行 one-hot 编码
        vec = DictVectorizer(sparse=False)
        # 预先定义所有可能的特征名
        all_feature_names = self._get_all_feature_names()
        # 用一个空字典来获取特征名顺序
        dummy = vec.fit_transform([{f: 0 for f in all_feature_names}])
        feature_matrix = vec.transform(features)
        return feature_matrix

    def _extract_features(self, case: "PatientCase") -> Dict[str, float]:
        """从单个 PatientCase 提取特征"""
        features = {}

        # === 诊断特征（one-hot） ===
        diag_prefixes = set()
        for diag in case.diagnoses:
            prefix = self._get_icd10_prefix(diag.code)
            diag_prefixes.add(prefix)

        for code in self.all_diagnosis_codes:
            features[f"diag_{code}"] = 1.0 if code in diag_prefixes else 0.0

        # === 手术特征（one-hot） ===
        proc_prefixes = set()
        for proc in case.procedures:
            prefix = self._get_icd9cm3_prefix(proc.code)
            proc_prefixes.add(prefix)

        for code in self.all_procedure_codes:
            features[f"proc_{code}"] = 1.0 if code in proc_prefixes else 0.0

        # === 人口统计学特征 ===
        if case.demographics:
            demo = case.demographics
            features["age"] = float(demo.age)
            features["age_0_17"] = 1.0 if demo.age < 18 else 0.0
            features["age_18_44"] = 1.0 if 18 <= demo.age <= 44 else 0.0
            features["age_45_59"] = 1.0 if 45 <= demo.age <= 59 else 0.0
            features["age_60_74"] = 1.0 if 60 <= demo.age <= 74 else 0.0
            features["age_75_plus"] = 1.0 if demo.age >= 75 else 0.0
            features["gender_male"] = 1.0 if demo.gender == "男" else 0.0
            features["gender_female"] = 1.0 if demo.gender == "女" else 0.0

            # 体重特征（新生儿低体重等）
            if demo.weight is not None:
                features["weight"] = demo.weight
                features["low_weight"] = 1.0 if demo.weight < 2.5 else 0.0
            else:
                features["weight"] = 0.0
                features["low_weight"] = 0.0
        else:
            features["age"] = 0.0
            features["age_0_17"] = 0.0
            features["age_18_44"] = 0.0
            features["age_45_59"] = 0.0
            features["age_60_74"] = 0.0
            features["age_75_plus"] = 0.0
            features["gender_male"] = 0.0
            features["gender_female"] = 0.0
            features["weight"] = 0.0
            features["low_weight"] = 0.0

        # === 入院类型特征 ===
        if case.demographics:
            features["admission_emergency"] = 1.0 if case.demographics.admission_type == "急诊" else 0.0
            features["admission_urgent"] = 1.0 if case.demographics.admission_type == "urgent" else 0.0
            features["admission_normal"] = 1.0 if case.demographics.admission_type == "普通" else 0.0
        else:
            features["admission_emergency"] = 0.0
            features["admission_urgent"] = 0.0
            features["admission_normal"] = 0.0

        # === 诊断和手术数量 ===
        features["num_diagnoses"] = float(len(case.diagnoses))
        features["num_procedures"] = float(len(case.procedures))
        features["has_procedure"] = 1.0 if len(case.procedures) > 0 else 0.0

        return features

    def _get_all_feature_names(self) -> List[str]:
        """获取所有特征名称"""
        names = []
        # 诊断特征
        for code in self.all_diagnosis_codes:
            names.append(f"diag_{code}")
        # 手术特征
        for code in self.all_procedure_codes:
            names.append(f"proc_{code}")
        # 人口统计学特征
        names.extend([
            "age", "age_0_17", "age_18_44", "age_45_59", "age_60_74", "age_75_plus",
            "gender_male", "gender_female", "weight", "low_weight",
            "admission_emergency", "admission_urgent", "admission_normal",
            "num_diagnoses", "num_procedures", "has_procedure"
        ])
        return names

    @staticmethod
    def _get_icd10_prefix(code: str) -> str:
        """获取 ICD-10 编码前缀（前3位，字母+数字）"""
        # 去掉点号后取前3位
        clean = code.replace(".", "").upper()
        return clean[:3] if len(clean) >= 3 else clean

    @staticmethod
    def _get_icd9cm3_prefix(code: str) -> str:
        """获取 ICD-9-CM-3 编码前缀（前3位，数字+小数点）"""
        # 取前3位
        clean = code.replace(".", "").upper()
        return clean[:3] if len(clean) >= 3 else clean

    def get_feature_importance_names(self) -> List[str]:
        """获取特征名称列表（与特征矩阵列对应）"""
        return self._get_all_feature_names()


class DRGMLPredictor:
    """DRG 分组 ML 预测器"""

    def __init__(self, model_type: str = "decision_tree"):
        """
        初始化 ML 预测器

        Args:
            model_type: 模型类型 "decision_tree" 或 "xgboost"
        """
        self.model_type = model_type
        self.feature_engine = FeatureEngine()
        self.label_encoder = LabelEncoder()
        self.model = None
        self._fitted = False
        self._classes: List[str] = []

    def train(
        self,
        cases: List["PatientCase"],
        drg_labels: List[str],
        max_depth: Optional[int] = 10,
        min_samples_split: int = 5,
        min_samples_leaf: int = 2,
        **kwargs
    ) -> Dict[str, Any]:
        """
        训练 ML 模型

        Args:
            cases: 患者案例列表
            drg_labels: 对应的 DRG 分组标签列表
            max_depth: 决策树最大深度
            min_samples_split: 最小分裂样本数
            min_samples_leaf: 最小叶子节点样本数
            **kwargs: 其他模型参数

        Returns:
            训练结果信息
        """
        if len(cases) != len(drg_labels):
            raise ValueError("cases 和 drg_labels 长度必须一致")

        if len(cases) < 10:
            raise ValueError("训练数据至少需要 10 条记录")

        # 拟合特征引擎
        self.feature_engine.fit(cases, drg_labels)

        # 转换特征
        X = self.feature_engine.transform(cases)

        # 编码标签
        self.label_encoder.fit(drg_labels)
        y = self.label_encoder.transform(drg_labels)
        self._classes = list(self.label_encoder.classes_)

        # 选择模型
        if self.model_type == "decision_tree":
            self.model = DecisionTreeClassifier(
                max_depth=max_depth,
                min_samples_split=min_samples_split,
                min_samples_leaf=min_samples_leaf,
                random_state=42,
                class_weight="balanced"
            )
        elif self.model_type == "xgboost":
            if not XGBOOST_AVAILABLE:
                raise ImportError("xgboost 未安装，请使用 decision_tree 或安装 xgboost")
            n_classes = len(self._classes)
            self.model = XGBClassifier(
                max_depth=max_depth,
                n_estimators=kwargs.get("n_estimators", 100),
                learning_rate=kwargs.get("learning_rate", 0.1),
                random_state=42,
                use_label_encoder=False,
                eval_metric="mlogloss",
                # 多分类设置
                objective="multi:softprob" if n_classes > 2 else "binary:logistic"
            )
        else:
            raise ValueError(f"不支持的模型类型: {self.model_type}")

        # 训练模型
        self.model.fit(X, y)
        self._fitted = True

        # 计算训练准确率
        train_score = self.model.score(X, y)

        return {
            "model_type": self.model_type,
            "n_samples": len(cases),
            "n_features": X.shape[1],
            "n_classes": len(self._classes),
            "classes": self._classes,
            "train_accuracy": train_score,
            "feature_names": self.feature_engine.get_feature_importance_names()
        }

    def cross_validate(
        self,
        cases: List["PatientCase"],
        drg_labels: List[str],
        cv: int = 5
    ) -> Dict[str, Any]:
        """
        交叉验证评估模型性能

        Args:
            cases: 患者案例列表
            drg_labels: 对应的 DRG 分组标签列表
            cv: 折数

        Returns:
            交叉验证结果
        """
        if not self._fitted:
            raise ValueError("模型未训练，请先调用 train()")

        X = self.feature_engine.transform(cases)
        y = self.label_encoder.transform(drg_labels)

        # 使用分层 K 折
        skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)

        if self.model_type == "decision_tree":
            scores = cross_val_score(self.model, X, y, cv=skf, scoring="accuracy")
        elif self.model_type == "xgboost":
            # 重新创建模型用于交叉验证（避免已训练模型影响）
            if self.model_type == "xgboost" and XGBOOST_AVAILABLE:
                temp_model = XGBClassifier(
                    max_depth=self.model.max_depth,
                    n_estimators=100,
                    random_state=42,
                    use_label_encoder=False,
                    eval_metric="mlogloss"
                )
                scores = cross_val_score(temp_model, X, y, cv=skf, scoring="accuracy")
            else:
                scores = cross_val_score(self.model, X, y, cv=skf, scoring="accuracy")

        return {
            "cv_scores": scores.tolist(),
            "mean_accuracy": float(np.mean(scores)),
            "std_accuracy": float(np.std(scores)),
            "min_accuracy": float(np.min(scores)),
            "max_accuracy": float(np.max(scores)),
            "n_folds": cv
        }

    def predict(self, case: "PatientCase") -> Tuple[str, "GroupConfidence"]:
        """
        预测单个患者案例的 DRG 分组

        Args:
            case: 患者案例

        Returns:
            (预测的 DRG 代码, 置信度评估)
        """
        if not self._fitted:
            raise ValueError("模型未训练，请先调用 train()")

        # 提取特征
        X = self.feature_engine.transform([case])

        # 预测
        y_pred = self.model.predict(X)[0]
        drg_code = self.label_encoder.inverse_transform([y_pred])[0]

        # 获取预测概率
        if hasattr(self.model, "predict_proba"):
            proba = self.model.predict_proba(X)[0]
            confidence = float(np.max(proba))

            # 找到 top-k 预测
            top_k_idx = np.argsort(proba)[-3:][::-1]
            top_k_probs = proba[top_k_idx]
            top_k_codes = self.label_encoder.inverse_transform(top_k_idx)
        else:
            confidence = 1.0
            top_k_codes = [drg_code]
            top_k_probs = [1.0]

        # 提取关键特征
        features = self._extract_key_features(case)

        # 构建置信度评估
        gc = GroupConfidence(
            confidence=confidence,
            model_used="ml_model",
            features={
                "top_predictions": [
                    {"drg_code": code, "probability": float(prob)}
                    for code, prob in zip(top_k_codes, top_k_probs)
                ],
                "key_features": features
            },
            explanation=self._generate_explanation(drg_code, confidence, features)
        )

        return drg_code, gc

    def predict_proba(self, cases: List["PatientCase"]) -> np.ndarray:
        """
        批量预测概率

        Args:
            cases: 患者案例列表

        Returns:
            概率矩阵 (n_samples, n_classes)
        """
        if not self._fitted:
            raise ValueError("模型未训练，请先调用 train()")

        X = self.feature_engine.transform(cases)
        return self.model.predict_proba(X)

    def get_feature_importance(self) -> Dict[str, float]:
        """获取特征重要性（仅决策树）"""
        if not self._fitted:
            raise ValueError("模型未训练，请先调用 train()")

        if self.model_type != "decision_tree":
            raise ValueError("特征重要性仅支持决策树模型")

        importances = self.model.feature_importances_
        names = self.feature_engine.get_feature_importance_names()

        # 排序
        sorted_idx = np.argsort(importances)[::-1]
        return {
            names[i]: float(importances[i])
            for i in sorted_idx[:20]  # 返回 top 20
        }

    def save_model(self, path: str):
        """保存模型到文件"""
        if not self._fitted:
            raise ValueError("模型未训练，请先调用 train()")

        model_data = {
            "model": self.model,
            "model_type": self.model_type,
            "feature_engine": self.feature_engine,
            "label_encoder": self.label_encoder,
            "classes": self._classes
        }
        joblib.dump(model_data, path)

    def load_model(self, path: str):
        """从文件加载模型"""
        model_data = joblib.load(path)
        self.model = model_data["model"]
        self.model_type = model_data["model_type"]
        self.feature_engine = model_data["feature_engine"]
        self.label_encoder = model_data["label_encoder"]
        self._classes = model_data["classes"]
        self._fitted = True

    def _extract_key_features(self, case: "PatientCase") -> Dict[str, Any]:
        """提取关键特征用于解释"""
        features = {}

        main_diag = case.main_diagnosis
        if main_diag:
            features["main_diagnosis"] = {
                "code": main_diag.code,
                "name": main_diag.name
            }

        if case.procedures:
            features["main_procedure"] = {
                "code": case.procedures[0].code,
                "name": case.procedures[0].name
            }

        if case.demographics:
            features["age"] = case.demographics.age
            features["gender"] = case.demographics.gender

        features["num_diagnoses"] = len(case.diagnoses)
        features["num_procedures"] = len(case.procedures)

        return features

    def _generate_explanation(
        self,
        drg_code: str,
        confidence: float,
        features: Dict[str, Any]
    ) -> str:
        """生成置信度说明"""
        if confidence >= 0.9:
            certainty = "高"
        elif confidence >= 0.7:
            certainty = "较高"
        elif confidence >= 0.5:
            certainty = "中等"
        else:
            certainty = "低"

        main_diag = features.get("main_diagnosis", {})
        diag_name = main_diag.get("name", "未知")

        return (
            f"模型预测 DRG 分组为 {drg_code}（{diag_name}），"
            f"置信度 {confidence*100:.1f}%，属于{certainty}可信度。"
        )


def train_from_csv(
    csv_path: str,
    model_type: str = "decision_tree",
    drg_column: str = "drg_code",
    **train_kwargs
) -> Tuple[DRGMLPredictor, Dict[str, Any]]:
    """
    从 CSV 文件训练 ML 模型的便捷函数

    Args:
        csv_path: CSV 文件路径
        model_type: 模型类型
        drg_column: DRG 分组标签列名
        **train_kwargs: 传递给 train() 的其他参数

    Returns:
        (训练好的模型, 训练结果)
    """
    from .data_loader import CSVReader

    # 读取数据
    reader = CSVReader()
    cases = reader.load_patient_cases(csv_path)

    # 提取标签
    df = pd.read_csv(csv_path)
    labels = df[drg_column].tolist()

    # 训练模型
    predictor = DRGMLPredictor(model_type=model_type)
    result = predictor.train(cases, labels, **train_kwargs)

    return predictor, result


# 辅助函数：从已分组数据生成训练数据集
def prepare_training_data(
    cases: List["PatientCase"],
    drg_results: List["DRGResult"]
) -> Tuple[List["PatientCase"], List[str]]:
    """
    准备训练数据

    Args:
        cases: 患者案例列表
        drg_results: 对应的 DRG 分组结果列表

    Returns:
        (cases, labels) 元组
    """
    if len(cases) != len(drg_results):
        raise ValueError("cases 和 drg_results 长度必须一致")

    valid_cases = []
    labels = []

    for case, result in zip(cases, drg_results):
        if isinstance(result, DRGResult):
            valid_cases.append(case)
            labels.append(result.drg_code)

    return valid_cases, labels
