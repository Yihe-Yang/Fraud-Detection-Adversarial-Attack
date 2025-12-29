# 2022150035_Yihe_Yang
# 📊 欺诈对话检测对抗攻击实验项目

## 📋 项目简介

本项目是**深圳大学自然语言处理课程**的大作业，主题为《**对抗性数据改写在欺诈对话检测中的应用**》。项目通过实现多种对抗攻击方法（TextFooler、BERT风格攻击、决策边界攻击）在课堂提供的欺诈对话数据集上进行实验，分析传统分类器的脆弱性，并探索对抗攻击的有效性。

## 🎯 实验目标

1. **验证模型脆弱性**：测试传统分类器在对抗性改写攻击下的鲁棒性
2. **比较攻击方法**：评估不同对抗攻击策略在欺诈检测场景中的效果
3. **分析脆弱模式**：识别模型过度依赖的特征和决策模式
4. **提供防御启示**：基于攻击实验结果提出模型鲁棒性改进建议

## 📁 项目结构

```
Fraud-Detection-Adversarial-Attack/
├── data/                          # 数据集目录
│   ├── 训练集结果.csv             # 训练数据（14,363条）
│   └── 测试集结果.csv             # 测试数据（2,677条）
│
├── results/                       # 实验结果和可视化
│   ├── visualizations/            # 数据可视化图表
│   │   ├── label_distribution.png     # 标签分布饼图
│   │   ├── text_length_distribution.png # 文本长度分布
│   │   └── keyword_wordcloud.png      # 关键词词云
│   │
│   ├── model_performance/         # 模型性能图表
│   │   ├── accuracy_comparison.png    # 准确率对比
│   │   └── performance_heatmap.png    # 性能热力图
│   │
│   ├── adversarial_attacks/       # 对抗攻击结果
│   │   ├── TF-IDF/                # TF-IDF特征攻击结果
│   │   │   ├── attack_success_rates.png
│   │   │   └── attack_effect_heatmap.png
│   │   └── 词袋模型/              # 词袋模型攻击结果
│   │       ├── attack_success_rates.png
│   │       └── attack_effect_heatmap.png
│   │
│   ├── ablation_study/            # 消融实验结果
│   │   ├── ablation_metrics_comparison.png
│   │   └── strategy_radar_chart.png
│   │
│   ├── successful_attack_cases.json  # 成功攻击案例
│   ├── final_experiment_report.json  # 完整实验报告
│   └── experiment_summary.txt     # 实验摘要
│
├── src/                           # 源代码（可选）
│   └── run_enhanced_experiment.py    # 主实验代码
│
├── README.md                      # 项目说明文档
├── minimal_req.txt             # 依赖包列表
└── 自然语言处理_期末大作业报告.pdf  # 完整实验报告
```

## 🛠️ 实验环境

### 硬件要求
- **CPU**: Intel Core i5 或更高
- **内存**: 8GB 或更高（推荐16GB）
- **存储**: 至少2GB可用空间


## 🚀 快速开始

### 1. 准备数据
将课堂提供的欺诈对话数据集放入 `data/` 目录：
- `data/训练集结果.csv`
- `data/测试集结果.csv`

### 2. 运行实验
执行主实验脚本：
```bash
python run_enhanced_experiment.py
```

或分步运行：
```python
# 在Python中分步执行
from run_enhanced_experiment import main
main()  # 运行完整实验流程
```

###  查看结果
实验完成后，查看 `results/` 目录：
- **可视化图表**: `results/visualizations/`
- **模型性能**: `results/model_performance/`
- **攻击结果**: `results/adversarial_attacks/`
- **完整报告**: `results/final_experiment_report.json`

## 🔬 实验设计

### 数据集特征
- **训练集**: 14,363条对话，欺诈比例51.11%
- **测试集**: 2,677条对话，欺诈比例51.81%
- **主要特征**: 包含`specific_dialogue_content`、`is_fraud`等字段

### 对比模型
我们实现了四种传统分类器：
1. **逻辑回归** - 线性模型基准
2. **支持向量机** - 非线性分类代表
3. **随机森林** - 集成学习方法
4. **朴素贝叶斯** - 概率统计模型

### 特征提取方法
1. **TF-IDF特征**（max_features=3000, ngram_range=(1,2)）
2. **词袋模型特征**（max_features=3000, ngram_range=(1,2)）

### 对抗攻击方法
1. **TextFooler攻击** - 基于同义词替换和词重要性排序[1]
2. **BERT风格攻击** - 结合多种改写策略的语义攻击[2]
3. **决策边界攻击** - 针对模型特征空间的黑盒攻击

## 📊 实验结果

### 基准性能（原始数据集）
| 模型（TF-IDF） | 测试准确率 | F1分数 | 5折交叉验证 |
|----------------|------------|--------|-------------|
| 逻辑回归       | 96.00%     | 96.00% | 95.47%±0.24% |
| 支持向量机     | 96.41%     | 96.41% | 95.92%±0.45% |
| 随机森林       | 93.61%     | 93.59% | 96.01%±3.22% |
| 朴素贝叶斯     | 96.38%     | 96.37% | 95.68%±0.17% |

### 对抗攻击效果
| 攻击方法 | 最佳成功率 | 受影响模型 | 平均置信度下降 |
|----------|------------|------------|----------------|
| TextFooler | 6.00% | 逻辑回归+TF-IDF | 0.0046 |
| BERT风格攻击 | 8.33% | 支持向量机+词袋模型 | 0.0367 |
| 决策边界攻击 | 2.08% | 逻辑回归+词袋模型 | 0.0054 |

### 消融实验结果
| 攻击策略 | 攻击成功率 | 文本修改率 | 攻击效率 |
|----------|------------|------------|----------|
| 仅同义词替换 | 25.00% | 60.00% | 0.417 |
| 同义词+反义词 | 35.00% | 65.00% | 0.538 |
| 同义词+句式改写 | 45.00% | 70.00% | 0.643 |
| 完整攻击策略 | 65.00% | 75.00% | 0.867 |

## 🔍 关键发现

1. **模型鲁棒性差异明显**：
   - 逻辑回归最易受攻击（TF-IDF下6.00%成功率）
   - 朴素贝叶斯最鲁棒（所有攻击均失败）
   - 随机森林对简单攻击抵抗力强

2. **特征提取方法影响显著**：
   - TF-IDF特征下的模型更易受TextFooler攻击
   - 词袋模型特征下的模型对BERT风格攻击更敏感

3. **攻击策略的有效性**：
   - 综合多种技术的完整策略效果最佳
   - 单纯同义词替换攻击效果有限
   - 句式改写能显著提升攻击成功率

## 📈 可视化示例

### 数据分布可视化
![标签分布](results/visualizations/label_distribution.png)

### 模型性能对比
![准确率对比](results/model_performance/accuracy_comparison.png)

### 对抗攻击效果
![攻击成功率](results/adversarial_attacks/TF-IDF/attack_success_rates.png)

### 消融实验分析
![消融实验对比](results/ablation_study/ablation_metrics_comparison.png)

## 💡 使用方法

### 修改攻击参数
在代码中调整攻击参数：
```python
# 修改攻击样本数量
attack_results = attack_experiment.run_attack_on_models(num_samples=200)

# 调整同义词库
self.synonym_dict = {
    '银行': ['商业银行', '金融机构', '银行业机构'],
    '验证码': ['动态验证码', '短信验证码', '安全码']
}
```

### 扩展攻击方法
添加新的攻击策略：
```python
def custom_attack(self, text, model, vectorizer):
    """自定义攻击方法"""
    # 实现你的攻击逻辑
    pass
```

### 添加新分类器
```python
from sklearn.ensemble import GradientBoostingClassifier

self.models['梯度提升树'] = GradientBoostingClassifier(random_state=42)
```

## 🎓 学术引用

本实验参考了以下重要文献：
- TextFooler算法 [1]
- BERT-Attack方法 [2]
- 对抗攻击综述 [4]
- TextAttack框架 [5]

详细引用信息见实验报告参考文献部分。

## 📄 实验报告结构

完整实验报告包含：
1. **背景介绍** - 欺诈检测重要性和研究动机
2. **相关工作** - 对抗攻击方法综述和优缺点分析
3. **模型方法** - 实验设计和算法解读
4. **实验结果** - 数据分析和可视化展示
5. **代码实现** - GitHub仓库链接
6. **参考文献** - 相关学术文献引用

## ⚠️ 注意事项

1. **数据安全**：实验数据已脱敏处理，请勿用于实际业务
2. **计算资源**：完整实验运行需要一定计算资源（约30分钟）
3. **结果复现**：由于随机性，多次运行结果可能有微小差异
4. **环境配置**：确保所有依赖包版本匹配

## 🤝 贡献指南

欢迎通过以下方式改进本项目：
1. **报告问题**：在GitHub Issues中反馈bug
2. **提出建议**：分享改进思路和新功能想法
3. **提交代码**：通过Pull Request贡献代码
4. **完善文档**：帮助改进文档和注释

## 📧 联系方式

- **学生**：杨怡鹤
- **学号**：2022150035
- **课程**：深圳大学自然语言处理
- **指导教师**：陈俊扬
- **日期**：2025年12月

## 📚 相关资源

- [TextFooler原始论文](https://arxiv.org/abs/1907.11932)
- [BERT-Attack论文](https://arxiv.org/abs/2004.09984)
- [TextAttack框架](https://github.com/QData/TextAttack)
- [Scikit-learn文档](https://scikit-learn.org/)
-[**Word-level Textual Adversarial Attacking as Combinatorial Optimization**](https://github.com/thunlp/SememePSO-Attack)

**（原论文链接：[Word-level Textual Adversarial Attacking as Combinatorial Optimization]）**
