"""
DRG 分组辅助决策系统 - 核心数据模型

定义诊断、手术操作、患者案例和分组结果的数据结构
"""

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
from datetime import datetime


@dataclass
class Diagnosis:
    """诊断信息（ICD-10 编码）"""
    code: str                    # 诊断编码，如 "J18.900"
    name: str                    # 诊断名称，如 "肺炎"
    is_main: bool = False        # 是否为主要诊断

    def __repr__(self) -> str:
        main标记 = " [主诊断]" if self.is_main else ""
        return f"Diagnosis({self.code}, {self.name}){main标记}"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "code": self.code,
            "name": self.name,
            "is_main": self.is_main
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Diagnosis":
        return cls(
            code=data.get("code", ""),
            name=data.get("name", ""),
            is_main=data.get("is_main", False)
        )


@dataclass
class Procedure:
    """手术/操作信息（ICD-9-CM-3 编码）"""
    code: str                    # 手术编码，如 "31.7400"
    name: str                    # 手术名称，如 "阑尾切除术"
    timing: str = "primary"     # 时机：primary(主要手术), secondary(辅助手术)

    def __repr__(self) -> str:
        return f"Procedure({self.code}, {self.name}, timing={self.timing})"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "code": self.code,
            "name": self.name,
            "timing": self.timing
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Procedure":
        return cls(
            code=data.get("code", ""),
            name=data.get("name", ""),
            timing=data.get("timing", "primary")
        )


@dataclass
class Demographics:
    """患者人口统计学信息"""
    age: int                     # 年龄
    gender: str = "未知"         # 性别：男/女/未知
    birth_date: Optional[str] = None  # 出生日期 YYYY-MM-DD
    weight: Optional[float] = None    # 体重（kg）
    height: Optional[float] = None     # 身高（cm）
    admission_type: str = "普通"      # 入院类型：普通/急诊/转诊
    discharge_type: str = "治愈"      # 出院类型：治愈/好转/未愈/死亡

    def __repr__(self) -> str:
        return f"Demographics(age={self.age}, gender={self.gender})"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "age": self.age,
            "gender": self.gender,
            "birth_date": self.birth_date,
            "weight": self.weight,
            "height": self.height,
            "admission_type": self.admission_type,
            "discharge_type": self.discharge_type
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Demographics":
        return cls(
            age=data.get("age", 0),
            gender=data.get("gender", "未知"),
            birth_date=data.get("birth_date"),
            weight=data.get("weight"),
            height=data.get("height"),
            admission_type=data.get("admission_type", "普通"),
            discharge_type=data.get("discharge_type", "治愈")
        )


@dataclass
class PatientCase:
    """患者案例完整信息"""
    id: str                              # 案例唯一标识
    diagnoses: List[Diagnosis] = field(default_factory=list)   # 诊断列表
    procedures: List[Procedure] = field(default_factory=list)  # 手术/操作列表
    demographics: Optional[Demographics] = None                  # 人口统计学信息
    admission_date: Optional[str] = None   # 入院日期 YYYY-MM-DD
    discharge_date: Optional[str] = None  # 出院日期 YYYY-MM-DD
    total_cost: Optional[float] = None     # 总费用
    hospital_name: str = ""                # 医院名称

    @property
    def main_diagnosis(self) -> Optional[Diagnosis]:
        """获取主要诊断"""
        for diag in self.diagnoses:
            if diag.is_main:
                return diag
        return self.diagnoses[0] if self.diagnoses else None

    @property
    def main_procedure(self) -> Optional[Procedure]:
        """获取主要手术"""
        for proc in self.procedures:
            if proc.timing == "primary":
                return proc
        return self.procedures[0] if self.procedures else None

    def __repr__(self) -> str:
        main_diag = self.main_diagnosis
        diag_str = f"主诊断:{main_diag.code}" if main_diag else "无诊断"
        return f"PatientCase(id={self.id}, {diag_str}, 手术数:{len(self.procedures)})"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "diagnoses": [d.to_dict() for d in self.diagnoses],
            "procedures": [p.to_dict() for p in self.procedures],
            "demographics": self.demographics.to_dict() if self.demographics else None,
            "admission_date": self.admission_date,
            "discharge_date": self.discharge_date,
            "total_cost": self.total_cost,
            "hospital_name": self.hospital_name
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PatientCase":
        return cls(
            id=data.get("id", ""),
            diagnoses=[Diagnosis.from_dict(d) for d in data.get("diagnoses", [])],
            procedures=[Procedure.from_dict(p) for p in data.get("procedures", [])],
            demographics=Demographics.from_dict(data["demographics"]) if data.get("demographics") else None,
            admission_date=data.get("admission_date"),
            discharge_date=data.get("discharge_date"),
            total_cost=data.get("total_cost"),
            hospital_name=data.get("hospital_name", "")
        )


@dataclass
class DRGResult:
    """DRG 分组结果"""
    drg_code: str                       # DRG 分组代码，如 "FJ19"
    drg_name: str                       # DRG 分组名称，如 "消化系统其他手术"
    mdc_code: str                        # MDC 主诊断大类代码，如 "FJ"
    mdc_name: str                        # MDC 主诊断大类名称
    adrg_code: str                       # ADRG 核心 DRG 代码
    adrg_name: str = ""                  # ADRG 核心 DRG 名称
    grouping_basis: str = ""             # 分组依据说明
    alternative_groups: List[Dict[str, str]] = field(default_factory=list)  # 备选分组列表

    def __repr__(self) -> str:
        return f"DRGResult({self.drg_code}, {self.drg_name}, MDC={self.mdc_code})"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "drg_code": self.drg_code,
            "drg_name": self.drg_name,
            "mdc_code": self.mdc_code,
            "mdc_name": self.mdc_name,
            "adrg_code": self.adrg_code,
            "adrg_name": self.adrg_name,
            "grouping_basis": self.grouping_basis,
            "alternative_groups": self.alternative_groups
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DRGResult":
        return cls(
            drg_code=data.get("drg_code", ""),
            drg_name=data.get("drg_name", ""),
            mdc_code=data.get("mdc_code", ""),
            mdc_name=data.get("mdc_name", ""),
            adrg_code=data.get("adrg_code", ""),
            adrg_name=data.get("adrg_name", ""),
            grouping_basis=data.get("grouping_basis", ""),
            alternative_groups=data.get("alternative_groups", [])
        )


@dataclass
class GroupConfidence:
    """分组置信度评估"""
    confidence: float                     # 置信度 0.0-1.0
    model_used: str                       # 使用的模型：rule_engine / ml_model / hybrid
    features: Dict[str, Any] = field(default_factory=dict)  # 关键特征
    explanation: str = ""                # 置信度说明

    def __repr__(self) -> str:
        conf_pct = f"{self.confidence * 100:.1f}%"
        return f"GroupConfidence({conf_pct}, model={self.model_used})"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "confidence": self.confidence,
            "model_used": self.model_used,
            "features": self.features,
            "explanation": self.explanation
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "GroupConfidence":
        return cls(
            confidence=data.get("confidence", 0.0),
            model_used=data.get("model_used", "rule_engine"),
            features=data.get("features", {}),
            explanation=data.get("explanation", "")
        )


@dataclass
class ErrorResult:
    """分组失败结果"""
    error_code: str                      # 错误代码
    error_message: str                   # 错误信息
    case_id: str = ""                     # 相关案例ID
    suggestion: str = ""                 # 修正建议

    def __repr__(self) -> str:
        return f"ErrorResult({self.error_code}: {self.error_message})"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "error_code": self.error_code,
            "error_message": self.error_message,
            "case_id": self.case_id,
            "suggestion": self.suggestion
        }


# 分组结果类型联合
GroupingResult = DRGResult | ErrorResult
