
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import seaborn as sns
import shap
from sklearn.metrics import roc_curve, auc
import pandas as pd
import numpy as np
from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import logrank_test

import tools


def plot_shap(file_, shap_values, features):
    # pdf = PdfPages(os.path.join(output_dir, f'SHAP_plot_of_{model_name}.pdf'))
    pdf = PdfPages(file_)
    shap.plots.beeswarm(shap_values, show=False, max_display=20)
    plt.tight_layout()
    pdf.savefig()
    plt.close()
    shap.plots.bar(shap_values, show=False, max_display=20)
    plt.tight_layout()
    pdf.savefig()
    plt.close()

    for feature in features:
        shap.plots.scatter(shap_values[:, feature], color=shap_values, show=False)
        plt.tight_layout()
        pdf.savefig()
        plt.close()

    pdf.close()


def plot_roc(file_, classifier, title):
    data_types = ['train', 'eval', 'test']
    # 绘制 ROC 曲线
    plt.figure(figsize=(8, 6))

    for data_type in data_types:
        if classifier[f'{data_type}_metrics'] is not None:
            labels = classifier[f'{data_type}_metrics']['raw_label']
            prob = classifier[f'{data_type}_metrics']['prob']
            fpr, tpr, thresholds = roc_curve(labels, prob)
            roc_auc = auc(fpr, tpr)  # 计算 AUC

            plt.plot(fpr, tpr, lw=2, label=f'{data_type} ROC curve (AUC = {roc_auc:.2f})')
            plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')

    # 设置图表样式
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate (FPR)')
    plt.ylabel('True Positive Rate (TPR)')
    plt.title(title)
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    pdf = PdfPages(file_)
    pdf.savefig()
    pdf.close()
    plt.close()


def plot_heatmap(model_res_all, fig_file, metrics_file, target_metric, highlight=None, figsize=(6, 15)):
    # 整理结果
    data = []
    for model_name, model_res in model_res_all.items():
        selector = model_res['selector']
        classifier = model_res['classifier']

        for data_type in ['train', 'eval', 'test']:
            if classifier[f'{data_type}_metrics'] is not None:
                line = [model_name,
                        data_type,
                        classifier[f'{data_type}_metrics']['MCC'],
                        classifier[f'{data_type}_metrics']['accuracy'],
                        classifier[f'{data_type}_metrics']['auc'],
                        classifier[f'{data_type}_metrics']['f1'],
                        classifier[f'{data_type}_metrics']['sensitivity'],
                        classifier[f'{data_type}_metrics']['specificity'],
                        classifier[f'{data_type}_metrics']['precision'],
                        classifier[f'{data_type}_metrics']['recall'],
                        classifier[f'{data_type}_metrics']['prob'],
                        classifier[f'{data_type}_metrics']['raw_label'],
                        classifier[f'{data_type}_metrics']['predict_label'],
                        selector['selected_features']]
                data.append(line)
    cols = ['model', 'data', 'MCC', 'accuracy', 'auc', 'f1', 'sensitivity', 'specificity', 'precision', 'recall', 'prob', 'raw_labels', 'predict_labels', 'selected_features']
    data = pd.DataFrame(data, columns=cols)
    data.to_csv(metrics_file, sep='\t', index=False)
    metrics = ['MCC', 'accuracy', 'auc', 'f1', 'sensitivity', 'specificity', 'precision', 'recall']
    data_types = ['train', 'eval', 'test']
    data_types = [i for i in data_types if i in data['data'].values.tolist()]
    pdf = PdfPages(fig_file)
    for metric in metrics:
        plot_data = []
        model_names = []
        for model, model_data in data.groupby('model'):
            line = []
            for data_type in data_types:
                value = model_data.loc[model_data['data'] == data_type, metric].values[0]
                line.append(value)
            plot_data.append(line)
            model_names.append(model)
        plot_data = pd.DataFrame(plot_data, columns=data_types, index=model_names)
        if metric == target_metric:
            # 将最优模型放到第一行
            index = [highlight] + [i for i in model_names if i != highlight]
            plot_data = plot_data.reindex(index)
        if len(data_types) == 1 and data_types[0] == 'train':
            plot_data = plot_data.sort_values(by='train', ascending=False)
        if 'eval' in data_types:
            plot_data = plot_data.sort_values(by='eval', ascending=False)
        # 创建热图
        plt.figure(figsize=figsize)

        # 使用蓝黄红渐变颜色（coolwarm）
        ax = sns.heatmap(plot_data,
                         annot=True,  # 显示数值
                         annot_kws={'size': 8},
                         fmt=".2f",  # 数值格式，保留两位小数
                         cmap='coolwarm',  # 蓝黄红渐变
                         center=plot_data.values.mean(),  # 颜色中心点
                         linewidths=0.5,  # 单元格边框宽度
                         linecolor='gray',  # 单元格边框颜色
                         cbar=True,  # 显示颜色条
                         cbar_kws={'shrink': 0.3,})  # 颜色条标签

        # 添加标题
        plt.title(metric, pad=20)

        ax.set_yticks(np.arange(len(plot_data.index)) + 0.5)  # 设置每个行对应的刻度位置
        ax.set_yticklabels(plot_data.index, rotation=0, fontsize=8)  # 调整字体大小

        if highlight is not None:
            # 获取y轴标签对象
            y_labels = ax.get_yticklabels()

            # 遍历标签并修改特定行的颜色
            for label in y_labels:
                if label.get_text() == highlight:
                    label.set_color('red')  # 设置为红色

        # 2. 将列标签移动到顶部
        ax.xaxis.set_ticks_position('top')
        ax.xaxis.set_label_position('top')

        # 调整布局
        plt.tight_layout()
        # plt.show()
        pdf.savefig()
        plt.close()
    pdf.close()


def plot_c_index(model_res_all,  fig_file, metrics_file, highlight=None, figsize=(6, 15)):
    data = []

    for model_name, model_res in model_res_all.items():
        line = [model_name, model_res['classifier']['c_index_train']]
        if model_res['classifier']['c_index_eval'] is not None:
            line.append(model_res['classifier']['c_index_eval'])
        if model_res['classifier']['c_index_test'] is not None:
            line.append(model_res['classifier']['c_index_test'])
        data.append(line)
    columns = ['model', 'train', 'eval', 'test']
    data = pd.DataFrame(data, columns=columns[0:len(data[0])])
    data.set_index('model', inplace=True, drop=True)
    if 'eval' in data.columns:
        data = data.sort_values(by='eval', ascending=False)
    else:
        data = data.sort_values(by='train', ascending=False)
    data.to_csv(metrics_file, sep='\t')

    pdf = PdfPages(fig_file)
    plt.figure(figsize=figsize)

    # 使用蓝黄红渐变颜色（coolwarm）
    ax = sns.heatmap(data,
                     annot=True,  # 显示数值
                     annot_kws={'size': 8},
                     fmt=".2f",  # 数值格式，保留两位小数
                     cmap='coolwarm',  # 蓝黄红渐变
                     center=data.values.mean(),  # 颜色中心点
                     linewidths=0.5,  # 单元格边框宽度
                     linecolor='gray',  # 单元格边框颜色
                     cbar=True,  # 显示颜色条
                     cbar_kws={'shrink': 0.3, })  # 颜色条标签

    # 添加标题
    plt.title('C-index', pad=20)

    ax.set_yticks(np.arange(len(data.index)) + 0.5)  # 设置每个行对应的刻度位置
    ax.set_yticklabels(data.index, rotation=0, fontsize=8)  # 调整字体大小

    if highlight is not None:
        # 获取y轴标签对象
        y_labels = ax.get_yticklabels()

        # 遍历标签并修改特定行的颜色
        for label in y_labels:
            if label.get_text() == highlight:
                label.set_color('red')  # 设置为红色

    # 2. 将列标签移动到顶部
    ax.xaxis.set_ticks_position('top')
    ax.xaxis.set_label_position('top')

    # 调整布局
    plt.tight_layout()
    pdf.savefig()
    plt.close()
    pdf.close()


def plot_KM(file_, classifier):
    kmf = KaplanMeierFitter()
    pdf = PdfPages(file_)
    for type_ in ['train', 'eval', 'test']:
        if classifier[f'{type_}_data'] is not None:
            data = classifier[f'{type_}_data']
            p = tools.my_logrank_test(data)
            hr, ci_lower, ci_upper = tools.cal_hr(data)
            fig, ax = plt.subplots(figsize=(10, 6))
            for group, df_group in classifier[f'{type_}_data'].groupby('risk_group'):
                kmf.fit(
                    durations=df_group['time'],
                    event_observed=df_group['status'],
                    label=group
                )
                kmf.plot_survival_function(ax=ax, ci_show=True)

            ax.set_title("Kaplan-Meier Curve by Risk Group")
            ax.set_xlabel("Time")
            ax.set_ylabel("Survival probability")

            # 第一个图例：高低风险组
            legend1 = ax.legend(
                loc='center left',
                bbox_to_anchor=(1.05, 0.6),
                frameon=False
            )
            ax.add_artist(legend1)

            legend_text = f"Log-rank p = {p:.3e}\nHR = {hr:.2f} ({ci_lower:.2f}-{ci_upper:.2f})"
            ax.text(
                1.05, 0.5, legend_text,
                transform=ax.transAxes,  # 坐标以轴为参照
                fontsize=11,
                va='center', ha='left'
            )

            plt.tight_layout()

            pdf.savefig()
            plt.close()
    pdf.close()
