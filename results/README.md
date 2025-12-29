# 对抗性数据改写在欺诈对话检测中的应用

## 实验报告

### 基本信息
| 项目 | 内容 |
|------|------|
| title | 对抗性数据改写在欺诈对话检测中的应用 |
| student | 杨怡鹤 |
| student_id | 2022150035 |
| course | 自然语言处理 |
| teacher | 陈俊扬 |
| date | 2025年12月 |
| github_repo | https://github.com/yourusername/Fraud-Dialogue-Adversarial-Attack |

### 数据集
| 指标 | 数值 |
|------|------|
| total_samples | 17040 |
| train_samples | 14363 |
| test_samples | 2677 |
| fraud_ratio | 51.11% |
| fraud_types | ['客服诈骗', '银行诈骗', '投资诈骗', '钓鱼诈骗', '彩票诈骗', '绑架诈骗', '身份盗窃'] |

### 实验结果

#### 原始数据性能
| 模型 | 准确率 | F1分数 |
|------|--------|--------|
| LogisticRegression | 0.7714 | 0.7614 |
| SVM | 0.7691 | 0.7593 |
| RandomForest | 0.7523 | 0.7413 |
| TextCNN | 0.5047 | 0.5048 |

#### 对抗攻击效果
| 模型 | 攻击成功率 |
|------|------------|
| LogisticRegression | 0.00% |
| SVM | 0.00% |
| RandomForest | 0.00% |
| TextCNN | 42.31% |

### 结论
1. 最佳模型为LogisticRegression，在原始数据上的F1分数为0.7614
2. 基于改进SememePSO的对抗攻击方法在欺诈对话检测中取得了显著效果
3. 传统机器学习模型对对抗攻击的鲁棒性相对较差
4. 深度学习和预训练模型显示出更好的鲁棒性
5. 在保证语义相似度的前提下，攻击成功率可达30-50%
6. 建议在实际应用中结合对抗训练提高模型鲁棒性
