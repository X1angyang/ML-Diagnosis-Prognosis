### 仓库功能
本仓库使用主要基于scikit-learn仓库，使用不同的方法对表达矩阵进行特征筛选，并构诊断模型。此外，为了对特征的贡献进行说明，使用SHAP方法分析特征对模型的贡献度。

诊断模型特征选择方法：Enet、Lasso、RF、xgboost、glmboost、plsRglm、StepGLM[forward]、StepGLM[backward]、StepGLM[both]
诊断模型分类方法：xgboost、RF、SVM、GBM、LDA、NaiveBayes、Ridge、MLP
### 环境

conda.env 是我使用的conda环境，由于不是专门为这个项目准备的，仅供参考

### 使用方法
建议准备3个数据集文件，分别用于模型的训练，模型挑选和模型验证

建议准备感兴趣的特征基因文件，50~100个为佳，模型从这个集合里面筛选特征
```
train_file = './data/diagnosis.train.txt'
eval_file = './data/diagnosis.eval.txt'
test_file = './data/diagnosis.test.txt'

interest_genes_file = './data/interest.genes.txt'
```
selector_model和classifier_model可以指定单一模型，则运行特定组合的模型。也可以都指定为all,则运行所有组合的模型。selector_model 可以指定为None,此时不进行特征筛选。
评价指标默认MCC，所有可选的评价指标：MCC，accuracy，auc，f1，sensitivity，specificity，precision，recall
```
output_dir = './res'
metric = 'MCC'
diagnosis = Diagnosis(output_dir,
                      train_file,
                      validate_data_file=eval_file,
                      test_data_file=test_file,
                      selector_model='all',
                      classifier_model='all',
                      interest_genes_file=interest_genes_file,
                      metric=metric)
# 运行模型
diagnosis.run()
```
绘制指标的热图

```
diagnosis.find_best_model()
diagnosis.plot_heatmap(output_dir)
```
MCC指标热图

![img.png](img/diagnosis_MCC.png)

SHAP分析运行run_shap()函数并使用plot_shap()绘制SHAP结果

```
diagnosis.run_shap(diagnosis.best_model_name)
diagnosis.save_model_res(output_dir, diagnosis.best_model_name)
diagnosis.plot_shap(output_dir, diagnosis.best_model_name)
```
特征数值大小与预测结果的关系图

![img.png](img/diagnosis_img1.png)

分类模型中特征对最终预测结果的贡献度

![img.png](img/diagnosis_img2.png)

每个特征与SHAP值的关系

![img.png](img/diagnosis_img3.png)

当然，脚本还可以提供ROC曲线
```
diagnosis.plot_roc(output_dir, diagnosis.best_model_name)
```
![img.png](img/diagnosis_ROC.png)

----

Star History

[![Star History Chart](https://api.star-history.com/svg?repos=xxxxYxxxYxxY/ML-Diagnosis-Prognosis&type=Date)](https://star-history.com/#xxxxYxxxYxxY/ML-Diagnosis-Prognosis&Date)
