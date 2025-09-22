import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from sklearn.metrics import roc_auc_score
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import RidgeClassifier
from sklearn.neural_network import MLPClassifier

import tools

# ---------------------------
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.utils import concordance_index

from sksurv.ensemble import GradientBoostingSurvivalAnalysis
from sksurv.metrics import concordance_index_censored
from sksurv.ensemble import RandomSurvivalForest


class DiagnosisClassifier:
    def __init__(self):
        pass

    def get_classifier(self, model):
        selector_list = {'xgboost': self._classifier_xgboost,
                         'RF': self._classifier_random_forest,
                         'SVM': self._classifier_svm,
                         'GBM': self._classifier_gbm,
                         'LDA': self._classifier_lda,
                         'NaiveBayes': self._classifier_naivebayes,
                         'Ridge': self._classifier_ridge,
                         'MLP': self._classifier_mlp}
        if model == 'all':
            return selector_list
        elif isinstance(model, list):
            dict_ = {}
            for i in model:
                if i in selector_list:
                    dict_[i] = selector_list[i]
            if len(dict_) == 0:
                raise ValueError("No model is selected")
            else:
                return dict_
        else:
            if model in selector_list:
                return {model: selector_list[model]}
            else:
                raise ValueError(f"{model} is not supported")

    def _classifier_xgboost(self, train_data, train_labels, eval_data=None, eval_labels=None,
                            test_data=None, test_labels=None,
                            params=None, random_state=42, thread=4, early_stopping_rounds=50,
                            cv=5):

        # 默认参数
        if params is None:
            params = {
                'objective': 'binary:logistic',
                'eval_metric': 'auc',
                'eta': 0.05,
                'max_depth': 6,
                'subsample': 0.8,
                'colsample_bytree': 0.8,
                'seed': random_state,
                'nthread': thread
            }

        dtrain = xgb.DMatrix(train_data, label=train_labels, feature_names=train_data.columns.tolist())
        if eval_data is None or eval_labels is None:
            deval = None
        else:
            deval = xgb.DMatrix(eval_data, label=eval_labels, feature_names=eval_data.columns.tolist())

        # test_data
        if test_data is None or test_labels is None:
            dtest = None
        else:
            dtest = xgb.DMatrix(test_data, label=test_labels, feature_names=test_data.columns.tolist())

        # 训练模型
        if eval_data is None or eval_labels is None:
            evals = [(dtrain, 'train'), (dtrain, 'train')]
        else:
            evals = [(dtrain, 'train'), (deval, 'eval')]
        # 先用cv确定最佳迭代次数
        cv_results = xgb.cv(
            params,
            dtrain,
            num_boost_round=1000,
            nfold=cv,
            early_stopping_rounds=early_stopping_rounds
        )

        best_rounds = cv_results.shape[0]  # 获取最佳迭代轮数
        model = xgb.train(
            params,
            dtrain,
            num_boost_round=best_rounds,
            evals=evals,
            early_stopping_rounds=early_stopping_rounds,
            verbose_eval=50
        )
        # tain 预测
        y_pred_prob_train = model.predict(dtrain)
        train_metrics = tools.get_metrics(train_labels, y_pred_prob_train)
        if eval_data is not None and eval_labels is not None:
            # eval 预测
            y_pred_prob_eval = model.predict(deval)
            eval_matrics = tools.get_metrics(eval_labels, y_pred_prob_eval)
        else:
            eval_matrics = None
        # test_data
        if test_data is not None and test_labels is not None:
            # test 预测
            y_pred_prob_test = model.predict(dtest)
            test_matrics = tools.get_metrics(test_labels, y_pred_prob_test)
        else:
            test_matrics = None


        # feature_importance, shap_values = shap_importance(model, train_data, 'xgboost')
        # print(shap_values)
        res = {'train_metrics': train_metrics,
               'eval_metrics': eval_matrics,
               'test_metrics': test_matrics,
               'model': model,
               # 'feature_importance': feature_importance,
               'name': 'xgboost',
               'type': 'classifier',
               # 'shap_values': shap_values,

               }
        return res


    def _classifier_random_forest(self, train_data, train_labels, eval_data=None, eval_labels=None,
                                  test_data=None, test_labels=None,
                                  params=None, random_state=42, thread=4):

        # 默认参数
        if params is None:
            params = {
                'n_estimators': 100,
                'max_depth': None,
                'min_samples_split': 2,
                'min_samples_leaf': 1,
                'max_features': 'sqrt',
                'bootstrap': True,
                'random_state': random_state,
                'n_jobs': thread,
                'class_weight': 'balanced'
            }

        # 转换为numpy数组（如果输入是DataFrame）
        if isinstance(train_data, pd.DataFrame):
            feature_names = train_data.columns.tolist()
            X_train = train_data.values
        else:
            feature_names = [f"Feature_{i}" for i in range(train_data.shape[1])]
            X_train = train_data

        y_train = np.array(train_labels)

        # 初始化模型
        model = RandomForestClassifier(**params)

        # 训练模型
        model.fit(X_train, y_train)

        # 训练集预测
        y_pred_prob_train = model.predict_proba(X_train)[:, 1]
        train_metrics = tools.get_metrics(y_train, y_pred_prob_train)

        # 验证集预测（如果有）
        if eval_data is not None and eval_labels is not None:
            if isinstance(eval_data, pd.DataFrame):
                X_eval = eval_data.values
            else:
                X_eval = eval_data

            y_eval = np.array(eval_labels)
            y_pred_prob_eval = model.predict_proba(X_eval)[:, 1]
            eval_metrics = tools.get_metrics(y_eval, y_pred_prob_eval)
        else:
            eval_metrics = None

        if test_data is not None and test_labels is not None:
            if isinstance(test_data, pd.DataFrame):
                X_test = test_data.values
            else:
                X_test = test_data

            y_test = np.array(test_labels)
            y_pred_prob_test = model.predict_proba(X_test)[:, 1]
            test_metrics = tools.get_metrics(y_test, y_pred_prob_test)
        else:
            test_metrics = None

        # 特征重要性
        # feature_importance, shap_values = shap_importance(model, train_data, 'RF')
        res = {
            'train_metrics': train_metrics,
            'eval_metrics': eval_metrics,
            'test_metrics': test_metrics,
            'model': model,
            # 'feature_importance': feature_importance,
            'name': 'RF',
            'type': 'classifier',
            # 'shap_values': shap_values
        }

        return res

    def _classifier_svm(self, train_data, train_labels, eval_data=None, eval_labels=None,
                        test_data=None, test_labels=None,
                        params=None, random_state=42):
        """
        SVM分类器实现
        参数:
            train_data: 训练数据 (DataFrame或array)
            train_labels: 训练标签
            eval_data: 验证数据 (可选)
            eval_labels: 验证标签 (可选)
            params: 参数字典 (可选)
            random_state: 随机种子
            thread: 线程数
            cv: 交叉验证折数 (用于参数调优)

        返回:
            包含评估结果和特征重要性(可选)的字典
        """
        # 默认参数
        if params is None:
            params = {
                'C': 1.0,
                'kernel': 'rbf',
                'gamma': 'scale',
                'probability': True,  # 必须为True才能使用predict_proba
                'random_state': random_state,
                'class_weight': 'balanced'
            }

        # 转换为numpy数组（如果输入是DataFrame）
        if isinstance(train_data, pd.DataFrame):
            feature_names = train_data.columns.tolist()
            X_train = train_data.values
        else:
            feature_names = [f"Feature_{i}" for i in range(train_data.shape[1])]
            X_train = train_data

        y_train = np.array(train_labels)

        # 初始化模型
        model = SVC(**params)

        # 训练模型
        model.fit(X_train, y_train)

        # 训练集预测
        y_pred_prob_train = model.predict_proba(X_train)[:, 1]
        train_metrics = tools.get_metrics(y_train, y_pred_prob_train)

        # 验证集预测（如果有）
        if eval_data is not None and eval_labels is not None:
            if isinstance(eval_data, pd.DataFrame):
                X_eval = eval_data.values
            else:
                X_eval = eval_data

            y_eval = np.array(eval_labels)
            y_pred_prob_eval = model.predict_proba(X_eval)[:, 1]
            eval_metrics = tools.get_metrics(y_eval, y_pred_prob_eval)
        else:
            eval_metrics = None
        if test_data is not None and test_labels is not None:
            if isinstance(test_data, pd.DataFrame):
                X_test = test_data.values
            else:
                X_test = test_data
            y_text = np.array(test_labels)
            y_pred_prob_test = model.predict_proba(X_test)[:, 1]
            test_metrics = tools.get_metrics(y_text, y_pred_prob_test)
        else:
            test_metrics = None

        # feature_importance, shap_values = shap_importance(model, train_data, 'SVM')
        res = {
            'train_metrics': train_metrics,
            'eval_metrics': eval_metrics,
            'test_metrics': test_metrics,
            'model': model,
            # 'feature_importance': feature_importance,
            'name': 'SVM',
            'type': 'classifier',
            # 'shap_values': shap_values
        }

        return res

    def _classifier_gbm(self, train_data, train_labels, eval_data=None, eval_labels=None,
                        test_data=None, test_labels=None,
                        params=None, random_state=42, thread=4, early_stopping_rounds=50,
                        cv=5):
        """
        GBM分类器实现（仿XGBoost接口风格）

        参数:
            train_data: 训练数据 (DataFrame或array)
            train_labels: 训练标签
            eval_data: 验证数据 (可选)
            eval_labels: 验证标签 (可选)
            params: 参数字典 (可选)
            random_state: 随机种子
            thread: 线程数
            early_stopping_rounds: 早停轮数
            cv: 交叉验证折数

        返回:
            包含评估结果和特征重要性的字典
        """
        # 默认参数
        if params is None:
            params = {
                'loss': 'log_loss',
                'learning_rate': 0.05,
                'n_estimators': 1000,
                'max_depth': 6,
                'min_samples_split': 2,
                'min_samples_leaf': 1,
                'max_features': 'sqrt',
                'subsample': 0.8,
                'random_state': random_state,
                'warm_start': False  # 修改为False，避免增量训练问题
            }

        # 转换为numpy数组
        if isinstance(train_data, pd.DataFrame):
            feature_names = train_data.columns.tolist()
            X_train = train_data.values
        else:
            feature_names = [f"Feature_{i}" for i in range(train_data.shape[1])]
            X_train = train_data

        y_train = np.array(train_labels)

        # 交叉验证确定最佳迭代次数
        if cv > 1:
            best_n_estimators = params['n_estimators']
            cv_scores = []

            kf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)

            for fold, (train_idx, val_idx) in enumerate(kf.split(X_train, y_train)):
                X_cv_train, X_cv_val = X_train[train_idx], X_train[val_idx]
                y_cv_train, y_cv_val = y_train[train_idx], y_train[val_idx]

                # 为每个折叠创建新模型
                fold_model = GradientBoostingClassifier(**{k: v for k, v in params.items()
                                                           if k not in ['n_estimators', 'warm_start']})

                best_score = -np.inf
                best_iter = 0
                no_improve = 0

                # 训练并评估不同n_estimators
                for n in range(50, params['n_estimators'] + 1, 50):
                    fold_model.set_params(n_estimators=n)
                    fold_model.fit(X_cv_train, y_cv_train)

                    y_pred = fold_model.predict_proba(X_cv_val)[:, 1]
                    score = roc_auc_score(y_cv_val, y_pred)

                    if score > best_score + 1e-4:
                        best_score = score
                        best_iter = n
                        no_improve = 0
                    else:
                        no_improve += 1

                    if no_improve >= early_stopping_rounds:
                        break

                cv_scores.append(best_iter)
                print(f"Fold {fold + 1} best n_estimators: {best_iter}")

            best_n_estimators = int(np.median(cv_scores))
            print(f"Selected n_estimators: {best_n_estimators}")
            params['n_estimators'] = best_n_estimators

        # 最终训练
        final_model = GradientBoostingClassifier(**params)
        final_model.fit(X_train, y_train)

        # 训练集预测
        y_pred_prob_train = final_model.predict_proba(X_train)[:, 1]
        train_metrics = tools.get_metrics(y_train, y_pred_prob_train)

        # 验证集预测（如果有）
        if eval_data is not None and eval_labels is not None:
            if isinstance(eval_data, pd.DataFrame):
                X_eval = eval_data.values
            else:
                X_eval = eval_data

            y_eval = np.array(eval_labels)
            y_pred_prob_eval = final_model.predict_proba(X_eval)[:, 1]
            eval_metrics = tools.get_metrics(y_eval, y_pred_prob_eval)
        else:
            eval_metrics = None
        # test
        if test_data is not None and test_labels is not None:
            if isinstance(test_data, pd.DataFrame):
                X_test = test_data.values
            else:
                X_test = test_data
            y_text = np.array(test_labels)
            y_pred_prob_test = final_model.predict_proba(X_test)[:, 1]
            test_metrics = tools.get_metrics(y_text, y_pred_prob_test)
        else:
            test_metrics = None

        # feature_importance, shap_values = shap_importance(final_model, train_data, 'GBM')
        res = {
            'train_metrics': train_metrics,
            'eval_metrics': eval_metrics,
            'test_metrics': test_metrics,
            'model': final_model,
            # 'feature_importance': feature_importance,
            'name': 'GBM',
            'type': 'classifier',
            'best_n_estimators': params['n_estimators'],
            # 'shap_values': shap_values
        }

        return res

    def _classifier_lda(self, train_data, train_labels, eval_data=None, eval_labels=None,
                        test_data=None, test_labels=None,
                        params=None, random_state=42, cv=5):
        """
        LDA分类器实现（保持与GBM相同的接口风格）

        参数:
            train_data: 训练数据 (DataFrame或array)
            train_labels: 训练标签
            eval_data: 验证数据 (可选)
            eval_labels: 验证标签 (可选)
            params: 参数字典 (可选)
            random_state: 随机种子
            cv: 交叉验证折数

        返回:
            包含评估结果和特征重要性的字典
        """
        # 默认参数（LDA参数较少）
        if params is None:
            params = {
                'solver': 'svd',  # 使用奇异值分解，不计算协方差矩阵
                'store_covariance': False,
                'tol': 1e-4,
                # 'random_state': random_state
            }

        # 转换为numpy数组
        if isinstance(train_data, pd.DataFrame):
            feature_names = train_data.columns.tolist()
            X_train = train_data.values
        else:
            feature_names = [f"Feature_{i}" for i in range(train_data.shape[1])]
            X_train = train_data

        y_train = np.array(train_labels)

        # 最终训练
        final_model = LinearDiscriminantAnalysis(**params)
        final_model.fit(X_train, y_train)

        # 训练集预测
        y_pred_prob_train = final_model.predict_proba(X_train)[:, 1]
        train_metrics = tools.get_metrics(y_train, y_pred_prob_train)

        # 验证集预测（如果有）
        if eval_data is not None and eval_labels is not None:
            if isinstance(eval_data, pd.DataFrame):
                X_eval = eval_data.values
            else:
                X_eval = eval_data

            y_eval = np.array(eval_labels)
            y_pred_prob_eval = final_model.predict_proba(X_eval)[:, 1]
            eval_metrics = tools.get_metrics(y_eval, y_pred_prob_eval)
        else:
            eval_metrics = None

        # test_data
        if test_data is not None and test_labels is not None:
            if isinstance(test_data, pd.DataFrame):
                X_test = test_data.values
            else:
                X_test = test_data
            y_text = np.array(test_labels)
            y_pred_prob_test = final_model.predict_proba(X_test)[:, 1]
            test_metrics = tools.get_metrics(y_text, y_pred_prob_test)
        else:
            test_metrics = None
        # feature_importance, shap_values = shap_importance(final_model, train_data, 'LDA')

        res = {
            'train_metrics': train_metrics,
            'eval_metrics': eval_metrics,
            'test_metrics': test_metrics,
            'model': final_model,
            # 'feature_importance': feature_importance,
            'name': 'LDA',
            'type': 'classifier',
            # 'shap_values': shap_values
            # 'cv_mean_score': np.mean(cv_scores) if cv > 1 else None
        }

        return res

    def _classifier_naivebayes(self, train_data, train_labels, eval_data=None, eval_labels=None,
                               test_data=None, test_labels=None,
                               params=None, random_state=42, cv=5):
        """
        朴素贝叶斯分类器实现（保持统一接口风格）

        参数:
            train_data: 训练数据 (DataFrame或array)
            train_labels: 训练标签
            eval_data: 验证数据 (可选)
            eval_labels: 验证标签 (可选)
            params: 参数字典 (可选)
            random_state: 随机种子（用于交叉验证分割）
            cv: 交叉验证折数

        返回:
            包含评估结果和特征重要性的字典
        """
        # 默认参数（GaussianNB参数较少）
        if params is None:
            params = {
                'var_smoothing': 1e-9  # 防止零方差的平滑参数
            }

        # 转换为numpy数组
        if isinstance(train_data, pd.DataFrame):
            feature_names = train_data.columns.tolist()
            X_train = train_data.values
        else:
            feature_names = [f"Feature_{i}" for i in range(train_data.shape[1])]
            X_train = train_data

        y_train = np.array(train_labels)

        # 最终训练
        final_model = GaussianNB(**params)
        final_model.fit(X_train, y_train)

        # 训练集预测
        y_pred_prob_train = final_model.predict_proba(X_train)[:, 1]
        train_metrics = tools.get_metrics(y_train, y_pred_prob_train)

        # 验证集预测（如果有）
        if eval_data is not None and eval_labels is not None:
            if isinstance(eval_data, pd.DataFrame):
                X_eval = eval_data.values
            else:
                X_eval = eval_data

            y_eval = np.array(eval_labels)
            y_pred_prob_eval = final_model.predict_proba(X_eval)[:, 1]
            eval_metrics = tools.get_metrics(y_eval, y_pred_prob_eval)
        else:
            eval_metrics = None
        # test_data
        if test_data is not None and test_labels is not None:
            if isinstance(test_data, pd.DataFrame):
                X_test = test_data.values
            else:
                X_test = test_data
            y_test = np.array(test_labels)
            y_pred_prob_test = final_model.predict_proba(X_test)[:, 1]
            test_metrics = tools.get_metrics(y_test, y_pred_prob_test)
        else:
            test_metrics = None

        # feature_importance, shap_values = shap_importance(final_model, train_data, 'NaiveBayes')
        res = {
            'train_metrics': train_metrics,
            'eval_metrics': eval_metrics,
            'test_metrics': test_metrics,
            'model': final_model,
            # 'feature_importance': feature_importance,
            'name': 'NaiveBayes',
            'type': 'classifier',
            # 'shap_values': shap_values
        }

        return res

    def _classifier_ridge(self, train_data, train_labels, eval_data=None, eval_labels=None,
                          test_data=None, test_labels=None,
                          params=None, random_state=42, cv=5):
        """
        Ridge分类器实现（保持统一接口风格）

        参数:
            train_data: 训练数据 (DataFrame或array)
            train_labels: 训练标签
            eval_data: 验证数据 (可选)
            eval_labels: 验证标签 (可选)
            params: 参数字典 (可选)
            random_state: 随机种子（用于交叉验证分割）
            cv: 交叉验证折数

        返回:
            包含评估结果和特征重要性的字典
        """
        # 默认参数
        if params is None:
            params = {
                'alpha': 1.0,  # 正则化强度
                'fit_intercept': True,  # 是否计算截距
                'tol': 1e-4,  # 优化容忍度
                'solver': 'auto',  # 自动选择最优求解器
                'random_state': random_state,
                'class_weight': None  # 类别权重
            }

        # 转换为numpy数组
        if isinstance(train_data, pd.DataFrame):
            feature_names = train_data.columns.tolist()
            X_train = train_data.values
        else:
            feature_names = [f"Feature_{i}" for i in range(train_data.shape[1])]
            X_train = train_data

        y_train = np.array(train_labels)

        # 最终训练
        final_model = RidgeClassifier(**params)
        final_model.fit(X_train, y_train)

        # 训练集预测（使用decision_function代替概率）
        y_score_train = final_model.decision_function(X_train)
        train_metrics = tools.get_metrics(y_train, tools.sigmoid(y_score_train))  # 需将分数转换为概率

        # 验证集预测（如果有）
        if eval_data is not None and eval_labels is not None:
            if isinstance(eval_data, pd.DataFrame):
                X_eval = eval_data.values
            else:
                X_eval = eval_data

            y_eval = np.array(eval_labels)
            y_score_eval = final_model.decision_function(X_eval)
            eval_metrics = tools.get_metrics(y_eval, tools.sigmoid(y_score_eval))
        else:
            eval_metrics = None
        # test_data
        if test_data is not None and test_labels is not None:
            if isinstance(test_data, pd.DataFrame):
                X_test = test_data.values
            else:
                X_test = test_data
            y_test = np.array(test_labels)
            y_score_test = final_model.decision_function(X_test)
            test_metrics = tools.get_metrics(y_test, tools.sigmoid(y_score_test))
        else:
            test_metrics = None

        # feature_importance, shap_values = shap_importance(final_model, train_data, 'Ridge')
        res = {
            'train_metrics': train_metrics,
            'eval_metrics': eval_metrics,
            'test_metrics': test_metrics,
            'model': final_model,
            # 'feature_importance': feature_importance,
            'name': 'Ridge',
            'type': 'classifier',
            # 'shap_values': shap_values
        }

        return res

    def _classifier_mlp(self, train_data, train_labels, eval_data=None, eval_labels=None,
                        test_data=None, test_labels=None,
                        params=None, random_state=42, early_stopping_rounds=50, cv=5):

        # 默认参数
        if params is None:
            params = {
                'hidden_layer_sizes': (64, 32),  # 2层隐藏层，分别为64和32个神经元
                'activation': 'relu',
                'solver': 'adam',
                'alpha': 0.0001,  # L2正则化系数
                'batch_size': 'auto',
                'learning_rate': 'constant',
                'learning_rate_init': 0.001,
                'max_iter': 200,
                'early_stopping': True,
                'validation_fraction': 0.1,
                'n_iter_no_change': early_stopping_rounds,
                'random_state': random_state
            }

        # 初始化模型
        model = MLPClassifier(**params)

        # 训练最终模型
        model.fit(train_data, train_labels)

        # 训练集预测
        y_pred_prob_train = model.predict_proba(train_data)[:, 1]
        train_metrics = tools.get_metrics(train_labels, y_pred_prob_train)

        # 验证集预测
        if eval_data is not None and eval_labels is not None:
            y_pred_prob_eval = model.predict_proba(eval_data)[:, 1]
            eval_metrics = tools.get_metrics(eval_labels, y_pred_prob_eval)
        else:
            eval_metrics = None

        # 测试集预测
        if test_data is not None and test_labels is not None:
            y_pred_prob_test = model.predict_proba(test_data)[:, 1]
            test_metrics = tools.get_metrics(test_labels, y_pred_prob_test)
        else:
            test_metrics = None

        # feature_importance, shap_values = shap_importance(model, train_data, 'MLP')

        res = {
            'train_metrics': train_metrics,
            'eval_metrics': eval_metrics,
            'test_metrics': test_metrics,
            'model': model,
            # 'feature_importance': feature_importance,
            'name': 'MLP',
            'type': 'classifier',
            # 'shap_values': shap_values
        }

        return res


class SurvivalModel:
    def __init__(self):
        self.selector = ''

    def get_classifier(self, model):
        selector_list = {'CoxPH': self._classifier_CoxPH,
                         'GBSA': self._classifier_GBSA_sksurv,
                         'RSF': self._classifier_RSF,
                         }
        if model == 'all':
            return selector_list
        elif isinstance(model, list):
            dict_ = {}
            for i in model:
                if i in selector_list:
                    dict_[i] = selector_list[i]
            if len(dict_) == 0:
                raise ValueError("No model is selected")
            else:
                return dict_
        else:
            if model in selector_list:
                return {model: selector_list[model]}
            else:
                raise ValueError(f"{model} is not supported")

    def _classifier_CoxPH(self,
                          train_exp,
                          train_survival,
                          eval_exp=None,
                          eval_survival=None,
                          test_exp=None,
                          text_survival=None):
        train_survival = train_survival.loc[train_exp.index, :]
        train_data = pd.concat([train_survival, train_exp], axis=1)
        train_data.dropna(inplace=True)

        # 模型构建
        cph = CoxPHFitter(penalizer=0.1)
        cph.fit(train_data, duration_col='time', event_col='status')

        c_index_train = concordance_index(train_data['time'], -cph.predict_partial_hazard(train_data), train_data['status'])

        train_data['risk_score'] = cph.predict_partial_hazard(train_data)
        median_score = train_data['risk_score'].median()
        train_data['risk_group'] = train_data['risk_score'].apply(lambda x: 'High risk' if x >= median_score else 'Low risk')

        if eval_exp is not None:
            eval_survival = eval_survival.loc[eval_exp.index, :]
            eval_data = pd.concat([eval_survival, eval_exp], axis=1)
            eval_data.dropna(inplace=True)
            c_index_eval = concordance_index(eval_data['time'], -cph.predict_partial_hazard(eval_data), eval_data['status'])
            eval_data['risk_score'] = cph.predict_partial_hazard(eval_data)
            # median_score = eval_data['risk_score'].median()
            eval_data['risk_group'] = eval_data['risk_score'].apply(lambda x: 'High risk' if x >= median_score else 'Low risk')
        else:
            eval_data = None
            c_index_eval = None
        if test_exp is not None:
            text_survival = text_survival.loc[test_exp.index, :]
            test_data = pd.concat([text_survival, test_exp], axis=1)
            test_data.dropna(inplace=True)
            c_index_test = concordance_index(test_data['time'], -cph.predict_partial_hazard(test_data), test_data['status'])
            test_data['risk_score'] = cph.predict_partial_hazard(test_data)
            test_data['risk_group'] = test_data['risk_score'].apply(lambda x: 'High risk' if x >= median_score else 'Low risk')
        else:
            test_data = None
            c_index_test = None

        # importance_df, shap_values_raw = shap_importance(cph, train_exp, 'CoxPH')
        # 结果提取
        results = {
            'summary': cph.summary,
            'coef': cph.summary['coef'].to_dict(),
            'hr': cph.summary['exp(coef)'].to_dict(),
            'p_values': cph.summary['p'].to_dict(),
            'c_index_train': c_index_train,
            'c_index_eval': c_index_eval,
            'c_index_test': c_index_test,
            'name': 'CoxPH',
            'type': 'classifier',
            'model': cph,
            'train_data': train_data,
            'eval_data': eval_data,
            'test_data': test_data,
        }

        return results

    def _classifier_GBSA_sksurv(self,
                                    train_exp,
                                    train_survival,
                                    eval_exp=None,
                                    eval_survival=None,
                                    test_exp=None,
                                    test_survival=None,
                                    n_estimators=1000,
                                    max_features='sqrt',
                                    learning_rate=0.1,
                                    min_samples_split=10,
                                    min_samples_leaf=5,
                                    dropout_rate=0.1,
                                    max_depth=3,
                                    random_state=42):
        # 对齐训练数据
        train_survival = train_survival.loc[train_exp.index, :]
        train_data = pd.concat([train_survival, train_exp], axis=1)
        train_data.dropna(inplace=True)

        # 转换 survival 数据为 structured array
        y_train = np.array([(bool(e), t) for e, t in zip(train_data['status'], train_data['time'])],
                           dtype=[('event', 'bool'), ('time', 'float')])
        X_train = train_exp.loc[train_data.index, :].values

        # 模型训练
        gb_cox = GradientBoostingSurvivalAnalysis(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            dropout_rate=dropout_rate,
            max_features=max_features,
            random_state=random_state
        )
        gb_cox.fit(X_train, y_train)

        # 训练集预测
        risk_train = gb_cox.predict(X_train)
        # c_index_train = concordance_index_censored(y_train['event'], y_train['time'], -risk_train)[0]
        c_index_train = gb_cox.score(X_train, y_train)
        train_data['risk_score'] = risk_train
        median_score = np.median(risk_train)
        train_data['risk_group'] = train_data['risk_score'].apply(
            lambda x: 'High risk' if x >= median_score else 'Low risk')

        # 验证集
        if eval_exp is not None:
            eval_survival = eval_survival.loc[eval_exp.index, :]
            eval_data = pd.concat([eval_survival, eval_exp], axis=1)
            eval_data.dropna(inplace=True)
            y_eval = np.array([(bool(e), t) for e, t in zip(eval_data['status'], eval_data['time'])],
                              dtype=[('event', 'bool'), ('time', 'float')])
            X_eval = eval_exp.loc[eval_data.index, :].values
            risk_eval = gb_cox.predict(X_eval)
            # c_index_eval = concordance_index_censored(y_eval['event'], y_eval['time'], -risk_eval)[0]
            c_index_eval = gb_cox.score(X_eval, y_eval)
            eval_data['risk_score'] = risk_eval
            eval_data['risk_group'] = eval_data['risk_score'].apply(
                lambda x: 'High risk' if x >= median_score else 'Low risk')
        else:
            eval_data = None
            c_index_eval = None

        # 测试集
        if test_exp is not None:
            test_survival = test_survival.loc[test_exp.index, :]
            test_data = pd.concat([test_survival, test_exp], axis=1)
            test_data.dropna(inplace=True)
            y_test = np.array([(bool(e), t) for e, t in zip(test_data['status'], test_data['time'])],
                              dtype=[('event', 'bool'), ('time', 'float')])
            X_test = test_exp.loc[test_data.index, :].values
            risk_test = gb_cox.predict(X_test)
            # c_index_test = concordance_index_censored(y_test['event'], y_test['time'], -risk_test)[0]
            c_index_test = gb_cox.score(X_test, y_test)
            test_data['risk_score'] = risk_test
            test_data['risk_group'] = test_data['risk_score'].apply(
                lambda x: 'High risk' if x >= median_score else 'Low risk')
        else:
            test_data = None
            c_index_test = None

        results = {
            'c_index_train': c_index_train,
            'c_index_eval': c_index_eval,
            'c_index_test': c_index_test,
            'name': 'GBSA',
            'type': 'classifier',
            'model': gb_cox,
            'train_data': train_data,
            'eval_data': eval_data,
            'test_data': test_data
        }

        return results

    def _classifier_RSF(self,
                        train_exp,
                        train_survival,
                        eval_exp=None,
                        eval_survival=None,
                        test_exp=None,
                        test_survival=None,
                        n_estimators=1000,
                        min_samples_split=10,
                        min_samples_leaf=5,
                        max_features="sqrt",
                        random_state=42):
        """
        Random Survival Forest 生存分析
        """
        # 对齐训练数据
        train_survival = train_survival.loc[train_exp.index, :]
        train_data = pd.concat([train_survival, train_exp], axis=1)
        train_data.dropna(inplace=True)

        # structured array 用于 scikit-survival
        y_train = np.array([(bool(e), t) for e, t in zip(train_data['status'], train_data['time'])],
                           dtype=[('event', 'bool'), ('time', 'float')])
        X_train = train_exp.loc[train_data.index, :].values

        # 模型训练
        rsf_model = RandomSurvivalForest(
            n_estimators=n_estimators,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            n_jobs=-1,
            random_state=random_state
        )
        rsf_model.fit(X_train, y_train)

        # 训练集预测
        risk_train = rsf_model.predict(X_train)
        # c_index_train = concordance_index_censored(y_train['event'], y_train['time'], -risk_train)[0]
        c_index_train = rsf_model.score(X_train, y_train)
        train_data['risk_score'] = risk_train
        median_score = np.median(risk_train)
        train_data['risk_group'] = train_data['risk_score'].apply(
            lambda x: 'High risk' if x >= median_score else 'Low risk')

        # 验证集
        if eval_exp is not None:
            eval_survival = eval_survival.loc[eval_exp.index, :]
            eval_data = pd.concat([eval_survival, eval_exp], axis=1)
            eval_data.dropna(inplace=True)

            y_eval = np.array([(bool(e), t) for e, t in zip(eval_data['status'], eval_data['time'])],
                              dtype=[('event', 'bool'), ('time', 'float')])
            X_eval = eval_exp.loc[eval_data.index, :].values
            risk_eval = rsf_model.predict(X_eval)
            # c_index_eval = concordance_index_censored(y_eval['event'], y_eval['time'], -risk_eval)[0]
            c_index_eval = rsf_model.score(X_eval, y_eval)
            eval_data['risk_score'] = risk_eval
            eval_data['risk_group'] = eval_data['risk_score'].apply(
                lambda x: 'High risk' if x >= median_score else 'Low risk')
        else:
            eval_data = None
            c_index_eval = None

        # 测试集
        if test_exp is not None:
            test_survival = test_survival.loc[test_exp.index, :]
            test_data = pd.concat([test_survival, test_exp], axis=1)
            test_data.dropna(inplace=True)

            y_test = np.array([(bool(e), t) for e, t in zip(test_data['status'], test_data['time'])],
                              dtype=[('event', 'bool'), ('time', 'float')])
            X_test = test_exp.loc[test_data.index, :].values
            risk_test = rsf_model.predict(X_test)
            # c_index_test = concordance_index_censored(y_test['event'], y_test['time'], -risk_test)[0]
            c_index_test = rsf_model.score(X_test, y_test)
            test_data['risk_score'] = risk_test
            test_data['risk_group'] = test_data['risk_score'].apply(
                lambda x: 'High risk' if x >= median_score else 'Low risk')
        else:
            test_data = None
            c_index_test = None

        results = {
            'c_index_train': c_index_train,
            'c_index_eval': c_index_eval,
            'c_index_test': c_index_test,
            'name': 'RSF',
            'type': 'classifier',
            'model': rsf_model,
            'train_data': train_data,
            'eval_data': eval_data,
            'test_data': test_data
        }
        return results
