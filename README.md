# DRG 分组辅助决策系统

基于诊断/手术编码和 DRG（疾病诊断相关分组）分组规则，辅助临床医生和信息科人员选择正确的 DRG 分组，减少因分组错误导致的收入损失和合规风险。

## 核心功能

### 规则引擎精确分组

- **MDC 主诊断分类**：根据 ICD-10 编码前缀自动判断主要诊断大类
- **ADRG 分组匹配**：根据诊断与手术操作组合，匹配对应的核心 DRG 分组
- **DRG 终分组确定**：综合患者特征（年龄、并发症等）确定最终 DRG 组

### ML 辅助预测

- 基于历史已分组数据训练机器学习模型
- 提供分组置信度评估
- 规则引擎与 ML 模型双模式互补

### 多种输出形式

- **CLI 界面**：快速批量处理患者数据
- **API 服务**：RESTful 接口，便于集成
- **Web 界面**：可视化操作，报告下载
- **HTML 报告**：详细分组依据和备选分组说明

## 功能特性

| 功能 | 说明 |
|------|------|
| ICD 编码验证 | 自动检验 ICD-10（诊断）和 ICD-9-CM-3（手术）编码格式 |
| 编码纠错建议 | 对格式正确的相似编码提供纠错建议 |
| 双模式分组 | 规则引擎（确定性）+ ML 模型（概率性） |
| 分组差异解释 | 规则与 ML 结果不一致时详细解释原因 |
| 批量处理 | 支持 CSV/Excel 文件批量分组 |
| 自定义规则 | 支持导入和维护自定义 DRG 分组规则 |

## 技术栈

- **Python 3.8+**
- **pandas** - 数据处理
- **scikit-learn / XGBoost** - 机器学习
- **FastAPI** - API 服务
- **Streamlit** - Web 界面
- **Click** - CLI 工具
- **Rich** - 终端美化
- **Jinja2** - 报告模板

## 安装

### 环境要求

- Python 3.8 或更高版本
- pip 包管理器
- Windows / Linux / macOS

### 安装步骤

#### 1. 克隆项目

```bash
cd drg-grouping-advisor
```

#### 2. 创建虚拟环境（推荐）

**Windows PowerShell:**
```powershell
python -m venv venv
.\venv\Scripts\activate
```

**Linux / macOS:**
```bash
python3 -m venv venv
source venv/bin/activate
```

#### 3. 安装依赖

```bash
pip install -r requirements.txt
```

#### 4. 配置环境变量（可选）

```bash
# 复制环境变量模板
cp .env.example .env

# 编辑 .env 文件配置以下选项（可选）
# API_PORT=8000
# WEB_PORT=8501
# MODEL_DIR=models
# DATA_DIR=data
# REPORTS_DIR=reports
```

#### 5. 验证安装

```bash
# 验证 Python 版本
python --version

# 验证依赖安装
pip list | grep -E "pandas|scikit-learn|fastapi|streamlit|click|rich"

# 验证 CLI 可用
python -m src.cli --help

# 验证数据加载
python -m src.cli validate --icd10 K35.2
```

#### 6. 下载示例数据（可选）

```bash
# 示例患者数据已包含在 data/ 目录
ls data/

# 如需更多测试数据，可使用内置工具生成模拟数据
python -c "from src.data_loader import generate_sample_data; generate_sample_data('data/generated.csv', 100)"
```

## 使用方式

### CLI 命令行工具

#### 基础命令

```bash
# 加载患者数据
python -m src.cli load --input data/patients_sample.csv

# 执行分组（默认输出到终端）
python -m src.cli group --input data/patients_sample.csv

# 指定输出目录
python -m src.cli group --input data/patients_sample.csv --output reports/

# 导出结果为指定格式
python -m src.cli group --input data/patients_sample.csv --export csv --output reports/
python -m src.cli group --input data/patients_sample.csv --export json --output reports/
python -m src.cli group --input data/patients_sample.csv --export excel --output reports/
```

#### 详细输出与调试

```bash
# 详细输出模式（显示分组依据）
python -m src.cli group --input data/patients_sample.csv --verbose

# 查看单个患者详细分组依据
python -m src.cli group --input data/patients_sample.csv --verbose --patient-id P001

# 显示完整差异解释（规则引擎 vs ML 模型）
python -m src.cli group --input data/patients_sample.csv --verbose --explain-discrepancy
```

#### 规则引擎与 ML 模型

```bash
# 仅使用规则引擎分组
python -m src.cli group --input data/patients_sample.csv --mode rule

# 仅使用 ML 模型预测
python -m src.cli group --input data/patients_sample.csv --mode ml

# 双模式分组（默认）
python -m src.cli group --input data/patients_sample.csv --mode hybrid

# 指定自定义规则文件
python -m src.cli group --input data/patients_sample.csv --rules rules/drg_rules_sample.yaml
```

#### 模型训练与预测

```bash
# 训练 ML 模型
python -m src.cli train --input data/patients_labeled.csv --model-type xgboost

# 使用训练好的模型批量预测
python -m src.cli predict --input data/patients_sample.csv --model models/drg_model.joblib

# 交叉验证评估模型性能
python -m src.cli train --input data/patients_labeled.csv --cross-validate --folds 5
```

#### 编码验证

```bash
# 验证 ICD 编码格式
python -m src.cli validate --icd10 K35.2
python -m src.cli validate --icd9cm3 47.0901

# 批量验证数据文件
python -m src.cli validate --input data/patients_sample.csv

# 获取编码纠错建议
python -m src.cli validate --icd10 K35.3 --suggest
```

### API 服务

```bash
# 启动 API 服务（默认端口 8000）
python -m src.api_server

# 自定义端口
python -m src.api_server --port 8080

# 服务启动后访问 http://localhost:8000/docs 查看交互式 API 文档
```

**主要接口**：

| 接口 | 方法 | 说明 |
|------|------|------|
| `/group` | POST | 单个患者分组 |
| `/group/batch` | POST | 批量分组 |
| `/group/upload` | POST | 文件上传分组 |
| `/model/train` | POST | 训练 ML 模型 |
| `/health` | GET | 健康检查 |

#### API 调用示例

**单个患者分组（curl）**

```bash
curl -X POST "http://localhost:8000/group" \
  -H "Content-Type: application/json" \
  -d '{
    "patient_id": "P001",
    "diagnoses": [
      {"code": "K35.2", "name": "急性阑尾炎伴腹膜脓肿", "is_main": true},
      {"code": "K63.3", "name": "肠脓肿", "is_main": false}
    ],
    "procedures": [
      {"code": "47.0901", "name": "阑尾切除术", "timing": "intraoperative"}
    ],
    "demographics": {
      "age": 45,
      "gender": "M"
    }
  }'
```

**单个患者分组（Python requests）**

```python
import requests

url = "http://localhost:8000/group"
payload = {
    "patient_id": "P001",
    "diagnoses": [
        {"code": "K35.2", "name": "急性阑尾炎伴腹膜脓肿", "is_main": True}
    ],
    "procedures": [
        {"code": "47.0901", "name": "阑尾切除术", "timing": "intraoperative"}
    ],
    "demographics": {"age": 45, "gender": "M"}
}

response = requests.post(url, json=payload)
print(response.json())
```

**批量分组（curl）**

```bash
curl -X POST "http://localhost:8000/group/batch" \
  -H "Content-Type: application/json" \
  -d '{
    "cases": [
      {
        "patient_id": "P001",
        "diagnoses": [{"code": "K35.2", "is_main": true}],
        "procedures": [{"code": "47.0901", "timing": "intraoperative"}],
        "demographics": {"age": 45, "gender": "M"}
      },
      {
        "patient_id": "P002",
        "diagnoses": [{"code": "O80.0", "is_main": true}],
        "procedures": [],
        "demographics": {"age": 28, "gender": "F"}
      }
    ],
    "mode": "hybrid"
  }'
```

**文件上传分组**

```bash
curl -X POST "http://localhost:8000/group/upload" \
  -F "file=@data/patients_sample.csv" \
  -F "mode=rule"
```

**训练 ML 模型（curl）**

```bash
curl -X POST "http://localhost:8000/model/train" \
  -H "Content-Type: application/json" \
  -d '{
    "data_file": "data/patients_labeled.csv",
    "model_type": "xgboost",
    "cross_validate": true,
    "folds": 5
  }'
```

**健康检查**

```bash
curl "http://localhost:8000/health"
# 返回: {"status": "healthy", "version": "1.0.0"}
```

### Web 界面

```bash
# 启动 Web 应用（默认端口 8501）
python -m src.web_app

# 自定义端口
python -m src.web_app --server.port 8502

# 访问 http://localhost:8501
```

#### Web 界面使用步骤

**1. 数据上传与分组**

- 打开浏览器访问 `http://localhost:8501`
- 在左侧边栏选择「数据上传」标签
- 点击「Browse files」按钮，选择 CSV 或 Excel 文件
- 选择分组模式：规则引擎 / ML 模型 / 双模式
- 点击「开始分组」按钮
- 分组完成后，结果将显示在主区域表格中

**2. 查看分组结果详情**

- 在结果表格中点击任意患者行
- 展开详细信息面板，显示：
  - MDC 分类结果
  - ADRG 匹配规则
  - 最终 DRG 分组
  - 分组置信度
  - 分组依据说明

**3. 置信度可视化**

- 选择「置信度分析」标签
- 查看整体置信度分布柱状图
- 识别低置信度案例（需要人工复核）
- 点击低置信度行查看差异解释

**4. 下载报告**

- 在结果表格下方点击「导出报告」
- 选择格式：HTML 报告 / CSV / Excel / JSON
- 报告将自动下载到本地

**5. 规则管理**

- 选择左侧「规则管理」标签
- 查看当前加载的 DRG 规则列表
- 点击「测试规则」输入诊断和手术编码
- 查看规则匹配结果
- 如需添加自定义规则，点击「导入规则」上传 YAML 文件

**6. 模型训练**

- 选择左侧「模型训练」标签
- 上传已标注的训练数据（CSV 格式）
- 选择模型类型：决策树 / XGBoost
- 设置是否启用交叉验证
- 点击「开始训练」
- 训练完成后可下载模型文件

#### Web 界面快捷操作

| 操作 | 描述 |
|------|------|
| 搜索患者 | 在结果表格顶部输入患者ID快速定位 |
| 排序 | 点击列标题排序结果 |
| 筛选 | 选择特定 DRG 组或置信度级别进行筛选 |
| 刷新 | 点击「刷新」按钮重新加载最新结果 |

## 目录结构

```
drg-grouping-advisor/
├── buymeacoffee.png          # 打赏图片
├── .gitignore                # Git 忽略配置
├── .env.example              # 环境变量模板
├── requirements.txt          # Python 依赖
├── README.md                 # 本文件
├── src/
│   ├── __init__.py
│   ├── models.py             # 核心数据模型
│   ├── data_loader.py        # HIS 数据读取
│   ├── mdc_classifier.py    # MDC 主诊断分类
│   ├── adrg_engine.py        # ADRG 分组规则引擎
│   ├── drg_grouper.py        # DRG 终分组
│   ├── hybrid_grouper.py     # 双模式分组
│   ├── ml_predictor.py       # ML 辅助预测
│   ├── explainer.py          # 分组差异解释
│   ├── icd_validator.py      # ICD 编码验证
│   ├── report_generator.py   # HTML 报告生成
│   ├── exporters.py          # 结果导出
│   ├── cli.py                # CLI 界面
│   ├── api_server.py         # FastAPI 服务
│   └── web_app.py            # Streamlit Web
├── data/
│   ├── patients_sample.csv   # 示例患者数据
│   └── patients_labeled.csv  # 已标注训练数据
├── rules/
│   └── drg_rules_sample.yaml # 示例 DRG 规则
├── templates/
│   └── report_template.html  # 报告 HTML 模板
├── reports/                   # 生成的报告输出
├── models/                    # 训练好的模型文件
└── tests/                     # 单元测试
```

## 示例输出

### CLI 输出示例

```
$ python -m src.cli group --input data/patients_sample.csv

╭─────────────────────────────────────────────────────────╮
│           DRG 分组辅助决策系统 - 分组结果                │
╭─────────────────────────────────────────────────────────╯

患者总数: 15
分组成功: 14
分组失败: 1

╭─────────────────────────────────────────────────────────╮
│ 分组结果概览                                            │
├─────────┬────────────┬───────────────┬────────┬────────┤
│ 患者ID  │ DRG 编码   │ DRG 名称       │ 模式   │ 置信度 │
├─────────┼────────────┼───────────────┼────────┼────────┤
│ P001    │ FR23       │ 消化系统手术   │ 规则   │ 高     │
│ P002    │ OB19       │ 阴道分娩      │ 规则   │ 高     │
│ P003    │ IJ19       │ 肌肉骨骼手术  │ 双模式 │ 中     │
╰─────────┴────────────┴───────────────┴────────┴────────╯
```

### 分组依据说明

当需要查看某个患者的详细分组依据时：

```
$ python -m src.cli group --input data/patients_sample.csv --verbose --patient-id P001

患者ID: P001
主要诊断: K35.2 急性阑尾炎伴腹膜脓肿
手术操作: 47.0901 阑尾切除术

MDC 分类:
  - MDC 代码: MDCG
  - MDC 名称: 消化系统疾病及功能障碍

ADRG 匹配:
  - FJ19 消化系统其他手术（主要）
  - GZ19 消化系统其他操作（备选）

最终 DRG 分组:
  - FR23 消化系统手术，无并发症

分组依据:
  1. 主要诊断 K35.2 属于 MDCG（消化系统）
  2. 手术操作 47.0901 匹配 ADRG FJ19
  3. 患者无重大并发症，符合 FR23 分组条件
```

## ICD 编码参考

系统支持以下 ICD 编码标准：

| 编码类型 | 标准 | 说明 |
|----------|------|------|
| 诊断编码 | ICD-10 | 如 K35.2（急性阑尾炎伴腹膜脓肿） |
| 手术操作 | ICD-9-CM-3 | 如 47.0901（阑尾切除术） |

## 常见问题（FAQ）

### Q: 分组结果与实际不一致怎么办？

A: 请检查以下几点：
1. 诊断编码是否准确
2. 手术操作编码是否完整
3. 患者基本信息（年龄、入院途径等）是否正确
4. 分组规则是否为最新版本
5. 查看详细输出（`--verbose`）确认分组依据是否符合预期

---

### Q: 如何添加自定义分组规则？

A: 有两种方式：

**方式一：编辑规则文件**
1. 在 `rules/` 目录下创建新的 YAML 文件
2. 按现有格式编写规则（参考 `rules/drg_rules_sample.yaml`）
3. 使用 `--rules` 参数加载：
   ```bash
   python -m src.cli group --input data/patients.csv --rules rules/my_custom_rules.yaml
   ```

**方式二：通过 Web 界面导入**
1. 打开 Web 界面 → 「规则管理」
2. 点击「导入规则」
3. 上传 YAML 规则文件

---

### Q: ML 模型预测不准确怎么办？

A: 可尝试以下方法改善：
1. **增加训练数据量**：建议 1000+ 条高质量已标注数据
2. **检查数据质量**：确保标注的 DRG 分组正确
3. **使用交叉验证**：评估模型是否过拟合
   ```bash
   python -m src.cli train --input data/patients_labeled.csv --cross-validate --folds 5
   ```
4. **尝试不同模型**：决策树 vs XGBoost

---

### Q: 如何处理 ICD 编码验证失败？

A: 系统支持编码纠错建议：
```bash
# 获取纠错建议
python -m src.cli validate --icd10 K35.3 --suggest

# 批量验证数据文件中的编码
python -m src.cli validate --input data/patients.csv
```
如果编码确实不在标准库中，可联系医院信息科确认正确的编码。

---

### Q: 规则引擎和 ML 模型结果不一致时以哪个为准？

A: 系统默认采用双模式分组：
- **一致时**：高可信，直接使用分组结果
- **不一致时**：标记为「需人工复核」，详细解释差异原因

建议由临床医生或编码员根据患者实际情况判断。规则引擎基于明确的编码规则，更适合标准病例；ML 模型参考历史数据分布，可能发现规则未覆盖的边缘情况。

---

### Q: 如何批量处理大量患者数据？

A: 推荐使用 CLI 批量处理：
```bash
# 批量分组并导出
python -m src.cli group --input data/large_batch.csv --output reports/ --export excel

# 或使用 API 批量接口
curl -X POST "http://localhost:8000/group/batch" -d '{"cases": [...]}'
```

对于超大文件（>10万条），建议分批处理以避免内存不足。

---

### Q: 生成的 HTML 报告在哪里？

A: 默认输出到 `reports/` 目录。可通过参数指定：
```bash
python -m src.cli group --input data/patients.csv --output /自定义路径/ --export html
```
报告包含分组汇总、分组依据、备选分组比较、差异解释等完整信息。

---

### Q: 如何查看系统的 ICD 编码支持范围？

A: 系统内置了标准 ICD-10 诊断编码和 ICD-9-CM-3 手术编码的主要分类规则。如需查看特定编码的分类结果：
```bash
python -m src.cli validate --icd10 K35
# 返回: MDCG - 消化系统疾病及功能障碍
```

---

### Q: API 服务如何配置生产环境？

A: 生产环境部署建议：
1. 使用 uvicorn 或 gunicorn 运行：
   ```bash
   pip install uvicorn
   uvicorn src.api_server:app --host 0.0.0.0 --port 8000 --workers 4
   ```
2. 配置反向代理（Nginx）
3. 启用 HTTPS
4. 设置 `.env` 中的环境变量
5. 考虑使用 Docker 容器化部署

## 许可证

本项目仅供学习和研究使用。

---

## 支持作者

如果您觉得这个项目对您有帮助，欢迎打赏支持！
Wechat:gdgdmp
![Buy Me a Coffee](buymeacoffee.png)

**Buy me a coffee (crypto)**

| 币种 | 地址 |
|------|------|
| BTC | `bc1qc0f5tv577z7yt59tw8sqaq3tey98xehy32frzd` |
| ETH / USDT | `0x3b7b6c47491e4778157f0756102f134d05070704` |
| SOL | `6Xuk373zc6x6XWcAAuqvbWW92zabJdCmN3CSwpsVM6sd` |