import os
import pandas as pd

from SelectorModel import DiagnosisFeatureSelector
from ClassifierModel import DiagnosisClassifier

import tools
import plot


class Diagnosis:
    def __init__(self, output_dir, train_data_file, validate_data_file=None, test_data_file=None, interest_genes_file=None,
                 selector_model='all', classifier_model='all', metric='MCC'):
        self.best_model_name = None
        self.best_model = None
        self.model_res_all = None

        self.output_dir = output_dir
        self.selector_model = selector_model
        self.classifier_model = classifier_model
        self.selector = DiagnosisFeatureSelector()
        self.classifier = DiagnosisClassifier()
        self.metric = metric
        # 读取数据
        if interest_genes_file is not None:
            interest_genes = self._read_interest_genes(interest_genes_file)
        else:
            interest_genes = None
        # 训练数据
        self.train_data, self.train_labels = self._read_data(train_data_file, interest_genes)
        # 验证数据
        if validate_data_file is not None:
            self.validate_data, self.validate_labels = self._read_data(validate_data_file, interest_genes)
        else:
            self.validate_data, self.validate_labels = None, None
        # 测试数据
        if test_data_file is not None:
            self.test_data, self.test_labels = self._read_data(test_data_file, interest_genes)
        else:
            self.test_data, self.test_labels = None, None
        self._common_gene_data()

    def _common_gene_data(self):
        common_genes = self.train_data.columns.values.tolist()
        if self.validate_data is not None:
            common_genes = [i for i in common_genes if i in self.validate_data.columns.values.tolist()]
        if self.test_data is not None:
            common_genes = [i for i in common_genes if i in self.test_data.columns.values.tolist()]
        self.train_data = self.train_data[common_genes].copy()
        if self.validate_data is not None:
            self.validate_data = self.validate_data[common_genes].copy()
        if self.test_data is not None:
            self.test_data = self.test_data[common_genes].copy()

    @staticmethod
    def _read_interest_genes(file_):
        interest_genes = pd.read_csv(file_, sep='\t', header=None)
        interest_genes = interest_genes[0].values.tolist()
        remove_genes = ['id', 'ID', 'Id', 'Gene', 'gene', 'GENE']
        interest_genes = [i for i in interest_genes if i not in remove_genes]
        return interest_genes

    @staticmethod
    def _read_data(file_, genes=None):
        data = pd.read_csv(file_, sep='\t', index_col=0)
        columns = data.columns.values.tolist()
        # control: 0, treat: 1
        labels = [0 if 'control' in i.lower() else 1 for i in columns]
        label_dict = {}
        for i in labels:
            if i in label_dict:
                label_dict[i] += 1
            else:
                label_dict[i] = 1
        if len(label_dict) == 1:
            raise ValueError(f'{os.path.basename(file_)}只有一种标签')
        print(f'Control: {label_dict[0]}, Treat: {label_dict[1]}')

        data = data.T
        if genes is not None:
            intersect = [i for i in genes if i in data.columns]
            data = data[intersect].copy()
        # 行为样本，列为基因
        return data, labels

    def plot_heatmap(self, output_dir, figsize=(6, 15)):
        metrics_file = os.path.join(output_dir, 'metrics.txt')
        fig_file = os.path.join(output_dir, 'metrics.pdf')
        plot.plot_heatmap(self.model_res_all, fig_file, metrics_file, target_metric=self.metric, highlight=self.best_model_name, figsize=figsize)

    def plot_roc(self, output_dir, model_name):
        classifier = self.model_res_all[model_name]['classifier']
        title = f'ROC of {model_name}'
        file_ = os.path.join(output_dir, f'ROC_of_{model_name}.pdf')
        plot.plot_roc(file_, classifier, title)

    def find_best_model(self):
        if self.model_res_all is not None:
            best_score = 0

            for model_name, model_res in self.model_res_all.items():
                classifier_res = model_res['classifier']
                selector_res = model_res['selector']
                if classifier_res['eval_metrics'] is not None:
                    if classifier_res['eval_metrics'][self.metric] > best_score:
                        best_score = classifier_res['eval_metrics'][self.metric]
                        self.best_model = model_res
                        self.best_model_name = model_name
                    elif classifier_res['eval_metrics'][self.metric] == best_score:
                        if len(selector_res['selected_features']) < len(self.best_model['selector']['selected_features']):
                            # 相同时，取少的基因
                            self.best_model = model_res
                            self.best_model_name = model_name
                        elif len(selector_res['selected_features']) == len(self.best_model['selector']['selected_features']):
                            # 相同时，查看训练集的评估值
                            if classifier_res['train_metrics'][self.metric] > self.best_model['classifier']['train_metrics'][self.metric]:
                                self.best_model = model_res
                                self.best_model_name = model_name
                else:
                    # 没有验证集，使用训练集
                    if classifier_res['train_metrics'][self.metric] > best_score:
                        best_score = classifier_res['train_metrics'][self.metric]
                        self.best_model = model_res
                        self.best_model_name = model_name
                    elif classifier_res['train_metrics'][self.metric] == best_score:
                        if len(selector_res['selected_features']) < len(self.best_model['selector']['selected_features']):
                            # 相同时，取少的基因
                            self.best_model = model_res
                            self.best_model_name = model_name

    def save_model_res(self, output_dir, model_name):
        if model_name == self.best_model_name:
            file_ = 'best_model_info.xlsx'
        else:
            file_ = model_name + '_info.xlsx'
        file_ = os.path.join(output_dir, file_)

        f = pd.ExcelWriter(file_)
        selector = self.model_res_all[model_name]['selector']
        classifier = self.model_res_all[model_name]['classifier']
        # 保存选择的特征
        selected_features = selector['selected_features']
        selector_importance = selector['importance']
        selected_features = pd.DataFrame({'selected_features': selected_features,
                                          'selected_importance': selector_importance})
        selected_features.to_excel(f, sheet_name='selected_features', index=False)
        if 'importance' in classifier and 'shap_values' in classifier:
            importance = classifier['importance']
            importance.to_excel(f, sheet_name='classifier_features', index=False)

        # 保存评估指标
        metrics = []
        label_names = ['prob', 'raw_label', 'predict_label']
        metric_names = [i for i in classifier['train_metrics'].keys() if i not in label_names]
        for data_type in ['train', 'eval', 'test']:
            key = f'{data_type}_metrics'
            if classifier[key] is not None:
                line = [data_type] + [classifier[key][i] for i in metric_names]
                metrics.append(line)
        metrics = pd.DataFrame(metrics, columns=['data_type'] + metric_names)
        metrics = metrics.T
        metrics.to_excel(f, sheet_name='metrics', header=None)
        # classify
        # 保存训练集结果
        train_name = self.train_data.index
        train_label = classifier['train_metrics']['raw_label']
        train_prob = classifier['train_metrics']['prob']
        train_predict = classifier['train_metrics']['predict_label']
        res = pd.DataFrame({'sample_id': train_name,
                            'true_label': train_label,
                            'predict_prob': train_prob,
                            'predict_label': train_predict})
        res.to_excel(f, sheet_name='train_classify_result', index=False)
        # 保存验证集结果
        if classifier['eval_metrics'] is not None:
            eval_name = self.validate_data.index
            eval_label = classifier['eval_metrics']['raw_label']
            eval_prob = classifier['eval_metrics']['prob']
            eval_predict = classifier['eval_metrics']['predict_label']
            res = pd.DataFrame({'sample_id': eval_name,
                                'true_label': eval_label,
                                'predict_prob': eval_prob,
                                'predict_label': eval_predict})
            res.to_excel(f, sheet_name='eval_classify_result', index=False)
        # 保存测试集结果
        if classifier['test_metrics'] is not None:
            test_name = self.test_data.index
            test_label = classifier['test_metrics']['raw_label']
            test_prob = classifier['test_metrics']['prob']
            test_predict = classifier['test_metrics']['predict_label']
            res = pd.DataFrame({'sample_id': test_name,
                                'true_label': test_label,
                                'predict_prob': test_prob,
                                'predict_label': test_predict})
            res.to_excel(f, sheet_name='test_classify_result', index=False)
        f.close()

    def save_best_model(self, output_dir):
        self.save_model_res(output_dir, self.best_model_name)

    def run_shap(self, model_name):
        model = self.model_res_all[model_name]
        selector = model['selector']
        classifier = model['classifier']
        data = self.train_data[selector['selected_features']].copy()
        print((model_name, classifier['type']))
        importance, shap_values = tools.shap_importance(classifier['model'], data, type_=classifier['name'])
        self.model_res_all[model_name]['classifier']['importance'] =  importance
        self.model_res_all[model_name]['classifier']['shap_values'] = shap_values

    def plot_shap(self, output_dir, model_name):
        shap_values = self.model_res_all[model_name]['classifier']['shap_values']
        features = self.model_res_all[model_name]['selector']['selected_features']
        file_ = os.path.join(output_dir, f'SHAP_plot_of_{model_name}.pdf')
        plot.plot_shap(file_, shap_values, features)

    def run(self):
        selectors = self.selector.get_selector(self.selector_model)
        classifiers = self.classifier.get_classifier(self.classifier_model)
        classifier_res_all = {}

        model_res_all = {}
        for selector_name, selector in selectors.items():
            selector_res = selector(self.train_data, self.train_labels)
            for item in selector_res:
                selector_name_ = item['name']
                train_data = self.train_data[item['selected_features']].copy()
                for classifier_name, classifier in classifiers.items():
                    print(f'{selector_name_}+{classifier_name}')
                    key = (tuple(item['selected_features']), classifier_name)
                    if key in classifier_res_all:
                        # 避免重复运行
                        classifier_res = classifier_res_all[key]
                        classifier_res['name'] = classifier_name
                    else:
                        if self.validate_data is not None and self.validate_labels is not None:
                            validate_data = self.validate_data[item['selected_features']].copy()
                        else:
                            validate_data = None
                        if self.test_data is not None and self.test_labels is not None:
                            test_data = self.test_data[item['selected_features']].copy()
                        else:
                            test_data = None
                        classifier_res = classifier(train_data, self.train_labels,
                                                    validate_data, self.validate_labels,
                                                    test_data, self.test_labels)
                    classifier_res_all[key] = classifier_res
                    # 保存所有模型
                    if selector_name_ is None:
                        model_name = classifier_name
                    else:
                        model_name = f'{selector_name_}+{classifier_name}'
                    model_res_all[model_name] = {'selector': item,
                                                 'classifier': classifier_res}

        if len(model_res_all):
            self.model_res_all = model_res_all


if __name__ == '__main__':
    train_file = './data/diagnosis.train.txt'
    eval_file = './data/diagnosis.eval.txt'
    test_file = './data/diagnosis.test.txt'

    interest_genes_file = './data/interest.genes.txt'
    output_dir = './res'
    metric = 'MCC'  # 模型筛选评价指标 【MCC，accuracy，auc，f1，sensitivity，specificity，precision，recall】
    diagnosis = Diagnosis(output_dir,
                          train_file,
                          validate_data_file=eval_file,
                          test_data_file=test_file,
                          selector_model='all',
                          classifier_model='all',
                          interest_genes_file=interest_genes_file,
                          metric=metric)
    diagnosis.run()
    diagnosis.find_best_model()
    diagnosis.plot_heatmap(output_dir)

    diagnosis.run_shap(diagnosis.best_model_name)
    diagnosis.save_model_res(output_dir, diagnosis.best_model_name)
    diagnosis.plot_shap(output_dir, diagnosis.best_model_name)
    diagnosis.plot_roc(output_dir, diagnosis.best_model_name)

