import os
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import ElasticNetCV, LassoCV
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import GridSearchCV
import statsmodels.api as sm
from concurrent.futures import ThreadPoolExecutor
from statsmodels.genmod.generalized_linear_model import GLM
import pandas as pd
from lifelines import CoxPHFitter
from sksurv.ensemble import RandomSurvivalForest
from sksurv.util import Surv
from sksurv.ensemble import GradientBoostingSurvivalAnalysis
from sklearn.inspection import permutation_importance
from sksurv.metrics import concordance_index_censored


def get_percentile_genes(A, ratio=0.9, col='importance'):
    # 按 importance 从大到小排序
    A_sorted = A.sort_values(col, ascending=False)
    # 计算 importance 的总和
    total_importance = A_sorted[col].sum()
    # 计算累计 importance 比例
    A_sorted['cumulative_ratio'] = A_sorted[col].cumsum() / total_importance
    # 找到第一个累计比例超过 90% 的行索引
    threshold_index = np.argmax(A_sorted['cumulative_ratio'] >= ratio)
    # 选取从开始到该索引的所有行（包括该索引行）
    A_top_percent = A_sorted.iloc[:threshold_index + 1]

    return A_top_percent


# 自定义评分函数：返回 C-index
def c_index_scorer(estimator, X, y):
    """
    estimator: 拟合好的模型
    X: 特征矩阵
    y: 结构化数组 (dtype=[('status', '?'), ('time', '<f8')])
    """
    risk_scores = -estimator.predict(X)  # 越大风险越高，因此取负号
    event_ind = y["status"]
    event_time = y["time"]
    result = concordance_index_censored(event_ind, event_time, risk_scores)
    return result[0]


class DiagnosisFeatureSelector:
    def __init__(self):
        pass
    def get_selector(self, model):
        selector_list = {'Enet': self._selector_multi_enet,
                         'lasso': self._selector_lasso,
                         'RF': self._selector_random_forest,
                         'xgboost': self._selector_xgboost,
                         'glmboost': self._selector_glmboost,
                         'plsRglm': self._selector_plsrglm,
                         'StepGLM[forward]': self._selector_stepglm_forward,
                         'StepGLM[backward]': self._selector_stepglm_backward,
                         'StepGLM[both]': self._selector_stepglm_both,}
        if model is None:
            return {'None': self._selector_None}
        elif model == 'all':
            return selector_list
        elif isinstance(model, list):
            dict_ = {}
            for i in model:
                if i in selector_list:
                    dict_[i] = selector_list[i]
            if len(dict_) == 0:
                raise ValueError("No supported model")
            else:
                return dict_
        else:
            if model in selector_list:
                selector = selector_list[model]
                dict_ = {model: selector}
                return dict_
            else:
                raise ValueError(f"{model} is not supported")

    @staticmethod
    def _selector_None(data, labels):

        res = [{'selected_features': data.columns.values.tolist(),
                'coefficients': [1] * data.shape[1],
                'importance': [1] * data.shape[1],
                'name': None,
                'type': 'selector'}]
        return res

    @staticmethod
    def _selector_enet_default(data, labels, top_k=20, l1_ratio=0.5, n_alphas=100, cv=5, random_state=42, thread=4):
        """
        Enet 特征筛选
        :param data: 基因表达数据，行为样本，列为基因
        :param labels: 标签
        :param top_k: 取重要性最高的k个基因
        :param l1_ratio: 正则化比例
        :param n_alphas: 自动搜索次数
        :param cv: 交叉验证书
        :param random_state:
        :param thread:
        :return:
        """
        scaler = StandardScaler()
        data_scaled = scaler.fit_transform(data)
        enet = ElasticNetCV(
            l1_ratio=l1_ratio,
            eps=0.001,  # alpha_min / alpha_max
            n_alphas=n_alphas,
            cv=cv,
            max_iter=10000,  # 增加迭代次数确保收敛
            random_state=random_state,
            selection='random',  # 对高维数据更稳定的优化算法
            n_jobs=thread  # 使用所有CPU核心
        )
        # 3. 训练模型
        enet.fit(data_scaled, labels)

        # 4. 筛选特征
        coefficients = enet.coef_
        info = pd.DataFrame({'gene': data.columns.values.tolist(),
                             'coefficients': coefficients,
                             'importance': np.abs(coefficients)})
        # 默认情况下选择所有非零系数特征
        selected = info[info['importance'] > 0]
        selected = selected.sort_values(by='importance', ascending=False)
        if top_k is not None:
            selected = selected.iloc[:top_k, ]
        res = [{'selected_features': selected['gene'].values.tolist(),
                'coefficients': selected['coefficients'].values.tolist(),
                'importance': selected['importance'].values.tolist(),
                'name': f'Enet[L1={l1_ratio}]',
                'type': 'selector'}]
        return res

    def _selector_multi_enet(self, data, labels, top_k=20, n_alphas=100, cv=5, random_state=42, thread=4):
        res = []
        for i in range(1, 10):
            l1_ratio = i / 10
            sub_res = self._selector_enet_default(data, labels, top_k, l1_ratio, n_alphas, cv, random_state, thread)
            res.extend(sub_res)
        return res

    @staticmethod
    def _selector_lasso(data, labels, top_k=20, thread=4, cv=5, random_state=42):
        """

        :param data:
        :param labels:
        :param top_k:
        :return:
        """
        # 标准化数据 (Lasso对特征尺度敏感)
        scaler = StandardScaler()
        data_scaled = scaler.fit_transform(data)

        # 3. Lasso 特征筛选
        # 使用交叉验证自动选择最佳alpha
        lasso_cv = LassoCV(
            alphas=None,  # 自动生成alpha序列
            cv=cv,  # 5折交叉验证
            max_iter=10000,
            n_jobs=thread,  # 使用所有CPU核心
            random_state=random_state,
            selection='random'  # 对高维数据更稳定
        )

        # 训练模型
        lasso_cv.fit(data_scaled, labels)

        coefficients = lasso_cv.coef_
        # 4. 提取筛选后的特征
        # 获取非零系数特征
        info = pd.DataFrame({'gene': data.columns.values.tolist(),
                             'coefficients': coefficients,
                             'importance': np.abs(coefficients)})
        # 默认情况下选择所有非零系数特征
        selected = info[info['importance'] > 0]
        selected = selected.sort_values(by='importance', ascending=False)
        if top_k is not None:
            selected = selected.iloc[:top_k,]

        res = [{'selected_features': selected['gene'].values.tolist(),
                'coefficients': selected['coefficients'].values.tolist(),
                'importance': selected['importance'].values.tolist(),
                'name': 'Lasso',
                'type': 'selector'}]
        return res

    @staticmethod
    def _selector_random_forest(data, labels, ratio=0.9, top_k=20, n_tree=5000, max_depth=5, thread=4, random_state=42):
        scaler = StandardScaler()
        data_scaled = scaler.fit_transform(data)

        # 训练RF模型
        rf = RandomForestRegressor(
            n_estimators=n_tree,  # 树的数量（越多重要性估计越稳定）
            max_depth=max_depth,  # 控制树的复杂度
            random_state=random_state,
            n_jobs=thread  # 并行计算
        )
        rf.fit(data_scaled, labels)

        # 获取特征重要性
        importance = rf.feature_importances_
        info = pd.DataFrame({'gene': data.columns.values.tolist(),
                             'importance': importance})

        selected = info.sort_values(by='importance', ascending=False)

        if top_k is not None:
            selected = selected.iloc[:top_k, ]
        elif ratio is not None:
            selected = get_percentile_genes(selected, ratio=ratio)
        selected = selected.sort_values(by='importance', ascending=False)

        res = [{'selected_features': selected['gene'].values.tolist(),
                'coefficients': None,
                'importance': selected['importance'].values.tolist(),
                'name': 'RF',
                'type': 'selector'}]
        return res

    @staticmethod
    def _selector_xgboost(data, labels, ratio=0.9, top_k=20, n_tree=5000, max_depth=5, random_state=42):
        scaler = StandardScaler()
        data_scaled = scaler.fit_transform(data)

        # 训练XGBoost模型
        xgb_model = xgb.XGBRegressor(
            n_estimators=n_tree,  # 树的数量
            max_depth=max_depth,  # 控制树的复杂度
            learning_rate=0.1,  # 学习率
            subsample=0.8,  # 防止过拟合
            colsample_bytree=0.8,  # 特征采样
            random_state=random_state,
            importance_type='weight'  # 重要性计算方式
        )
        xgb_model.fit(data_scaled, labels)

        # 获取特征重要性 (多种类型)
        importance_types = ['weight', 'gain', 'cover', 'total_gain', 'total_cover']
        importance = {}
        for imp_type in importance_types:
            xgb_model.set_params(importance_type=imp_type)
            xgb_model.fit(data_scaled, labels)
            importance[imp_type] = xgb_model.feature_importances_

        # 转换为DataFrame
        importance_df = pd.DataFrame(importance, index=range(data.shape[1]))
        importance_df['mean_importance'] = importance_df.mean(axis=1)
        importance_df['gene'] = data.columns.values.tolist()
        selected = importance_df.sort_values('mean_importance', ascending=False)
        if top_k is not None:
            selected = selected.iloc[:top_k, ]
        elif ratio is not None:
            selected = get_percentile_genes(selected, ratio=ratio, col='mean_importance')
        res = [{'selected_features': selected['gene'].values.tolist(),
                'coefficients': None,
                'importance': selected['mean_importance'].values.tolist(),
                'name': 'xgboost',
                'type': 'selector'}]
        return res

    @staticmethod
    def _selector_glmboost(data, labels, ratio=0.9, top_k=20, n_tree=5000, random_state=42):
        scaler = StandardScaler()
        data_scaled = scaler.fit_transform(data)
        # 构建glmBoost风格模型（带L1正则化的GBDT）
        gb_model = GradientBoostingRegressor(
            loss='squared_error',  # 回归任务
            # loss='log_loss',     # 分类任务
            n_estimators=n_tree,  # 迭代次数（类似R的mstop）
            learning_rate=0.01,  # 收缩系数（类似R的nu）
            max_depth=1,  # 树深度=1（类似glmBoost的基学习器）
            subsample=0.8,  # 随机采样
            min_samples_split=5,  # 防止过拟合
            random_state=random_state
        )

        # 训练模型
        gb_model.fit(data_scaled, labels)

        # 获取特征重要性
        importance = gb_model.feature_importances_
        info = pd.DataFrame({'gene': data.columns.values.tolist(),
                             'importance': importance})

        selected = info.sort_values(by='importance', ascending=False)

        if top_k is not None:
            selected = selected.iloc[:top_k,]
        elif ratio is not None:
            selected = get_percentile_genes(selected, ratio=ratio)
        res = [{'selected_features': selected['gene'].values.tolist(),
                'coefficients': None,
                'importance': selected['importance'].values.tolist(),
                'name': 'glmboost',
                'type': 'selector'}]
        return res

    @staticmethod
    def _selector_plsrglm(data, labels, top_k=20, thread=4, cv=5):
        """
        PLS-RGLM (Partial Least Squares Regression with Generalized Linear Models) feature selection

        :param data: Input feature matrix
        :param labels: Target labels
        :param top_k: Number of top features to select (optional)
        :param thread: Number of threads for parallel processing
        :param cv: Number of cross-validation folds
        :return: Dictionary containing selected features and their importance scores
        """
        # 标准化数据 (PLS对特征尺度敏感)
        scaler = StandardScaler()
        data_scaled = scaler.fit_transform(data)

        # 1. 确定最佳成分数
        # 使用交叉验证选择最佳n_components
        pls = PLSRegression()
        param_grid = {'n_components': range(1, min(10, data.shape[1]) + 1)}
        grid_search = GridSearchCV(
            pls,
            param_grid=param_grid,
            cv=cv,
            n_jobs=thread
        )
        grid_search.fit(data_scaled, labels)
        best_n_components = grid_search.best_params_['n_components']

        # 2. 拟合最终PLS模型
        final_pls = PLSRegression(n_components=best_n_components)
        final_pls.fit(data_scaled, labels)

        # 3. 计算变量重要性投影(VIP)分数
        # 修正VIP分数计算，确保与特征数量一致
        t = final_pls.x_scores_  # 得分矩阵 (n_samples, n_components)
        w = final_pls.x_weights_  # 权重矩阵 (n_features, n_components)
        q = final_pls.y_loadings_  # Y载荷 (n_targets, n_components)

        # 确保q是二维数组，即使对于单目标问题
        q = np.atleast_2d(q)

        # 计算每个成分的SS (修正后)
        t_norm_sq = np.sum(t ** 2, axis=0)  # ||t_i||^2 for each component
        q_sq = np.sum(q ** 2, axis=0)  # Σ_k q_{k,i}^2 for each component
        ss_per_component = q_sq * t_norm_sq

        # 计算总SS
        total_ss = np.sum(ss_per_component)

        # 计算VIP分数 (向量化)
        w_sq = w ** 2
        numerator = w_sq @ ss_per_component  # 矩阵乘法 (n_features, n_components) @ (n_components,)
        vip_scores = np.sqrt((data.shape[1] * numerator) / total_ss)

        # 确保VIP分数是一维数组，与特征数量一致
        vip_scores = vip_scores.flatten()
        # importance = np.abs(final_pls.coef_.flatten())
        # 4. 提取筛选后的特征
        info = pd.DataFrame({
            'gene': data.columns.values.tolist(),
            'coefficients': final_pls.coef_.flatten(),  # PLS回归系数
            'importance': vip_scores
        })

        # 默认情况下选择VIP分数大于1的特征(常用阈值)
        selected = info[info['importance'] > 1]
        if top_k is not None:
            selected = selected.sort_values(by='importance', ascending=False).iloc[:top_k,]
        res = [{
            'selected_features': selected['gene'].values.tolist(),
            'coefficients': selected['coefficients'].values.tolist(),
            'importance': selected['importance'].values.tolist(),
            'name': 'plsRglm',
            'type': 'selector'
        }]
        return res

    @staticmethod
    def _selector_stepglm_forward(data, labels, top_k=20, thread=4, family='binomial', max_steps=150):
        """
        Forward Stepwise GLM feature selection

        :param data: Input feature matrix
        :param labels: Target labels
        :param top_k: Number of top features to select (optional)
        :param thread: Number of threads for parallel processing
        :param family: GLM family ('gaussian', 'binomial', 'poisson', etc.)
        :return: Dictionary containing selected features and their importance scores
        """
        # 标准化数据
        scaler = StandardScaler()
        data_scaled = scaler.fit_transform(data)
        data_df = pd.DataFrame(data_scaled, columns=data.columns)

        # 定义GLM族
        if family == 'gaussian':
            glm_family = sm.families.Gaussian()
        elif family == 'binomial':
            glm_family = sm.families.Binomial()
        elif family == 'poisson':
            glm_family = sm.families.Poisson()
        else:
            raise ValueError(f"Unsupported family: {family}")

        # 初始化变量
        selected_features = []
        remaining_features = data_df.columns.tolist()
        feature_importance = []
        base_score = None

        # 前向逐步选择
        n = 0
        while len(remaining_features) > 0:
            n += 1
            print(n)
            if n > max_steps:
                break
            def evaluate_feature(feat):
                current_features = selected_features + [feat]
                X = sm.add_constant(data_df[current_features])
                model = sm.GLM(labels, X, family=glm_family)

                # 使用正则化拟合（alpha=0.1）后计算AIC
                try:
                    reg_result = model.fit_regularized(alpha=0.1)
                    fake_result = model.fit(start_params=reg_result.params, maxiter=0)
                    return {'feature': feat, 'score': fake_result.aic}
                except:
                    # 若正则化失败，退回普通拟合
                    plain_result = model.fit()
                    return {'feature': feat, 'score': plain_result.aic}

            # 并行评估特征
            with ThreadPoolExecutor(max_workers=thread) as executor:
                results = list(executor.map(evaluate_feature, remaining_features))

            # 选择最佳特征
            best_result = min(results, key=lambda x: x['score'])
            best_feature = best_result['feature']
            best_score = best_result['score']

            # 首次迭代时计算空模型AIC
            if len(selected_features) == 0:
                null_model = sm.GLM(labels, sm.add_constant(np.ones(len(labels))), family=glm_family)
                null_result = null_model.fit()
                base_score = null_result.aic

            # 记录结果
            selected_features.append(best_feature)
            remaining_features.remove(best_feature)
            feature_importance.append(base_score - best_score)

            # 提前停止
            if top_k is not None and len(selected_features) >= top_k:
                break

        # 准备输出结果
        info = pd.DataFrame({
            'gene': selected_features,
            'coefficients': np.nan,  # 暂填充NaN
            'importance': feature_importance
        })

        # 拟合最终模型获取真实系数
        if len(selected_features) > 0:
            X_final = sm.add_constant(data_df[selected_features])
            final_model = sm.GLM(labels, X_final, family=glm_family).fit()
            info['coefficients'] = final_model.params[1:].values  # 排除截距项

        # 按top_k或重要性阈值筛选
        if top_k is not None:
            info = info.iloc[:top_k]  # 前向逐步已按重要性顺序添加
        else:
            info = info[info['importance'] > 0]  # 默认剔除负重要性特征

        return [{
            'selected_features': info['gene'].tolist(),
            'coefficients': info['coefficients'].tolist(),
            'importance': info['importance'].tolist(),
            'name': 'StepGLM[forward]',
            'type': 'selector',
            'family': family
        }]

    @staticmethod
    def _selector_stepglm_backward(data, labels, top_k=20, thread=4, family='binomial', max_steps=150):
        """
        Backward Stepwise GLM feature selection

        :param data: Input feature matrix
        :param labels: Target labels
        :param top_k: Number of top features to select (optional)
        :param thread: Number of threads for parallel processing
        :param family: GLM family ('gaussian', 'binomial', 'poisson', etc.)
        :return: Dictionary containing selected features and their importance scores
        """
        # 标准化数据
        scaler = StandardScaler()
        data_scaled = scaler.fit_transform(data)
        data_df = pd.DataFrame(data_scaled, columns=data.columns)

        # 定义GLM族
        if family == 'gaussian':
            glm_family = sm.families.Gaussian()
        elif family == 'binomial':
            glm_family = sm.families.Binomial()
        elif family == 'poisson':
            glm_family = sm.families.Poisson()
        else:
            raise ValueError(f"Unsupported family: {family}")

        # 初始化变量：从全模型开始
        remaining_features = data_df.columns.tolist()
        selected_features = remaining_features.copy()  # 初始包含所有特征
        feature_importance = []
        full_model_score = None

        # 后向逐步选择
        n = 0
        while len(selected_features) > 1:  # 至少保留1个特征
            n += 1
            print(n)
            if n > max_steps:
                break
            def evaluate_feature(feat):
                # 尝试移除当前特征
                trial_features = [f for f in selected_features if f != feat]
                X = sm.add_constant(data_df[trial_features])
                model = sm.GLM(labels, X, family=glm_family)

                # 使用正则化拟合后计算AIC
                try:
                    reg_result = model.fit_regularized(alpha=0.1)
                    fake_result = model.fit(start_params=reg_result.params, maxiter=0)
                    return {'feature': feat, 'score': fake_result.aic}
                except:
                    # 若正则化失败，退回普通拟合
                    plain_result = model.fit()
                    return {'feature': feat, 'score': plain_result.aic}

            # 并行评估移除每个特征的影响
            with ThreadPoolExecutor(max_workers=thread) as executor:
                results = list(executor.map(evaluate_feature, selected_features))

            # 找到移除后对模型影响最小的特征（AIC增加最少）
            best_result = min(results, key=lambda x: x['score'])
            removed_feature = best_result['feature']
            best_score = best_result['score']

            # 首次迭代时计算全模型AIC
            if len(selected_features) == len(remaining_features):
                X_full = sm.add_constant(data_df[selected_features])
                full_model = sm.GLM(labels, X_full, family=glm_family).fit()
                full_model_score = full_model.aic

            # 记录移除特征的重要性（全模型AIC与当前AIC的差值）
            feature_importance.append(full_model_score - best_score)
            selected_features.remove(removed_feature)

            # 如果指定了top_k，提前停止
            if top_k is not None and len(selected_features) <= top_k:
                break

        # 准备输出结果
        info = pd.DataFrame({
            'gene': selected_features,
            'coefficients': np.nan,  # 暂填充NaN
            'importance': feature_importance[-len(selected_features):]  # 取最后k个重要性值
        })

        # 拟合最终模型获取真实系数
        if len(selected_features) > 0:
            X_final = sm.add_constant(data_df[selected_features])
            final_model = sm.GLM(labels, X_final, family=glm_family).fit()
            info['coefficients'] = final_model.params[1:].values  # 排除截距项

        # 按top_k筛选
        if top_k is not None:
            info = info.iloc[:top_k]
        else:
            info = info[info['importance'] > 0]  # 默认剔除负重要性特征

        return [{
            'selected_features': info['gene'].tolist(),
            'coefficients': info['coefficients'].tolist(),
            'importance': info['importance'].tolist(),
            'name': 'StepGLM[backward]',
            'type': 'selector',
            'family': family
        }]

    @staticmethod
    def _selector_stepglm_both(data, labels, top_k=20, thread=4, family='binomial',
                                        max_steps=150, early_stop_patience=5):
        """
        Bidirectional Stepwise GLM feature selection (Combines Forward + Backward steps)

        :param data: Input feature matrix
        :param labels: Target labels
        :param top_k: Number of top features to select (optional)
        :param thread: Number of threads for parallel processing
        :param family: GLM family ('gaussian', 'binomial', 'poisson', etc.)
        :param max_steps: Maximum total steps (forward + backward)
        :param early_stop_patience: Stop if no improvement for N steps
        :return: Dictionary containing selected features and their importance scores
        """
        # 标准化数据
        scaler = StandardScaler()
        data_scaled = scaler.fit_transform(data)
        data_df = pd.DataFrame(data_scaled, columns=data.columns)

        # 定义GLM族
        if family == 'gaussian':
            glm_family = sm.families.Gaussian()
        elif family == 'binomial':
            glm_family = sm.families.Binomial()
        elif family == 'poisson':
            glm_family = sm.families.Poisson()
        else:
            raise ValueError(f"Unsupported family: {family}")

        # 初始化变量
        selected_features = []
        remaining_features = data_df.columns.tolist()
        feature_importance = []
        best_score = np.inf
        no_improvement_count = 0
        step_history = []

        # 空模型AIC（用于前向重要性计算）
        null_model = sm.GLM(labels, sm.add_constant(np.ones(len(labels))), family=glm_family)
        null_score = null_model.fit().aic

        # 双向逐步迭代
        for step in range(max_steps):
            # --- 前向步骤 ---
            if remaining_features:
                def forward_eval(feat):
                    current_features = selected_features + [feat]
                    X = sm.add_constant(data_df[current_features])
                    model = sm.GLM(labels, X, family=glm_family)
                    try:
                        reg_result = model.fit_regularized(alpha=0.1)
                        fake_result = model.fit(start_params=reg_result.params, maxiter=0)
                        return {'feature': feat, 'score': fake_result.aic}
                    except:
                        plain_result = model.fit()
                        return {'feature': feat, 'score': plain_result.aic}

                with ThreadPoolExecutor(max_workers=thread) as executor:
                    forward_results = list(executor.map(forward_eval, remaining_features))

                best_forward = min(forward_results, key=lambda x: x['score'])
                forward_score = best_forward['score']
                forward_feat = best_forward['feature']
            else:
                forward_score = np.inf

            # --- 后向步骤 ---
            if len(selected_features) > 1:
                def backward_eval(feat):
                    trial_features = [f for f in selected_features if f != feat]
                    X = sm.add_constant(data_df[trial_features])
                    model = sm.GLM(labels, X, family=glm_family)
                    try:
                        reg_result = model.fit_regularized(alpha=0.1)
                        fake_result = model.fit(start_params=reg_result.params, maxiter=0)
                        return {'feature': feat, 'score': fake_result.aic}
                    except:
                        plain_result = model.fit()
                        return {'feature': feat, 'score': plain_result.aic}

                with ThreadPoolExecutor(max_workers=thread) as executor:
                    backward_results = list(executor.map(backward_eval, selected_features))

                best_backward = min(backward_results, key=lambda x: x['score'])
                backward_score = best_backward['score']
                backward_feat = best_backward['feature']
            else:
                backward_score = np.inf

            # --- 决定步骤方向 ---
            if forward_score < backward_score and forward_score < best_score:
                # 执行前向步骤
                selected_features.append(forward_feat)
                remaining_features.remove(forward_feat)
                current_score = forward_score
                step_type = 'forward'
                feature_importance.append(null_score - forward_score)  # 前向重要性
            elif backward_score < best_score:
                # 执行后向步骤
                selected_features.remove(backward_feat)
                remaining_features.append(backward_feat)
                current_score = backward_score
                step_type = 'backward'
                feature_importance.pop()  # 移除被删特征的重要性
            else:
                # 无改进，提前停止
                no_improvement_count += 1
                if no_improvement_count >= early_stop_patience:
                    break
                continue

            # 记录最佳得分
            if current_score < best_score:
                best_score = current_score
                no_improvement_count = 0
            else:
                no_improvement_count += 1

            step_history.append({
                'step': step + 1,
                'type': step_type,
                'feature': forward_feat if step_type == 'forward' else backward_feat,
                'score': current_score,
                'n_features': len(selected_features)
            })

            # 检查top_k停止条件
            if top_k is not None and len(selected_features) >= top_k:
                break

            # 提前停止
            if no_improvement_count >= early_stop_patience:
                break

        # 准备输出结果
        info = pd.DataFrame({
            'gene': selected_features,
            'coefficients': np.nan,
            'importance': feature_importance[-len(selected_features):]  # 对齐特征数
        })

        # 拟合最终模型获取系数
        if len(selected_features) > 0:
            X_final = sm.add_constant(data_df[selected_features])
            final_model = sm.GLM(labels, X_final, family=glm_family).fit()
            info['coefficients'] = final_model.params[1:].values  # 排除截距项

        # 按top_k筛选
        if top_k is not None:
            info = info.iloc[:top_k]
        else:
            info = info[info['importance'] > 0]

        return [{
            'selected_features': info['gene'].tolist(),
            'coefficients': info['coefficients'].tolist(),
            'importance': info['importance'].tolist(),
            'name': 'StepGLM[both]',
            'type': 'selector',
            'family': family,
            'steps': step_history  # 新增：记录迭代历史
        }]


class PrognosisFeatureSelector:
    def __init__(self):
        pass

    def get_selector(self, model):
        selector_list = {'UnivariateCox': self._selector_univariate_cox,
                         'LassoCox': self._selector_lasso_cox,
                         'RidgeCox': self._selector_ridge_cox,
                         'EnetCox': self._selector_multi_cox,
                         'RSF': self._selector_rsf,
                         'GBSA': self._selector_GBSA,
                         'PLSCox': self._selector_pls_cox
                         }
        if model is None:
            return {'None': self._selector_None}
        elif model == 'all':
            return selector_list
        elif isinstance(model, list):
            dict_ = {}
            for i in model:
                if i in selector_list:
                    dict_[i] = selector_list[i]
            if len(dict_) == 0:
                raise ValueError("No supported model")
            else:
                return dict_
        else:
            if model in selector_list:
                selector = selector_list[model]
                dict_ = {model: selector}
                return dict_
            else:
                raise ValueError(f"{model} is not supported")

    @staticmethod
    def _selector_None(expr_df, survival_df):

        res = [{'selected_features': expr_df.columns.values.tolist(),
                'coefficients': [1] * expr_df.shape[1],
                'importance': [1] * expr_df.shape[1],
                'name': None,
                'type': 'selector'}]
        return res

    def _selector_univariate_cox(self, expr_df: pd.DataFrame, survival_df: pd.DataFrame, top_k: int = 20, p=0.05):
        """
        使用单因素Cox回归进行特征筛选。

        参数
        ----
        expr_df : pd.DataFrame
            基因表达矩阵，行名为样本，列名为基因。
        survival_df : pd.DataFrame
            生存信息，行名为样本，必须包含 'time' 和 'status' 列。
            - time: 生存时间
            - status: 结局(1=事件, 0=删失)
        top_k : int
            选择前k个基因。
        sort_by : str
            排序方式:
            - "p": 按p值升序
            - "HR": 按HR绝对值降序

        返回
        ----
        pd.DataFrame
            包含基因名、HR、95%CI、p值的结果表。
        """
        results = []

        # 确保样本顺序一致
        survival_df = survival_df.loc[expr_df.index]

        for gene in expr_df.columns:
            df = pd.concat([survival_df, expr_df[[gene]]], axis=1)
            cph = CoxPHFitter()
            try:
                cph.fit(df, duration_col="time", event_col="status")
                summary = cph.summary.loc[gene]
                results.append({
                    "gene": gene,
                    "HR": summary["exp(coef)"],
                    "HR_lower95": summary["exp(coef) lower 95%"],
                    "HR_upper95": summary["exp(coef) upper 95%"],
                    "p": summary["p"]
                })
            except Exception as e:
                # 如果拟合失败，跳过该基因
                continue

        results_df_raw = pd.DataFrame(results)
        results_df = results_df_raw[results_df_raw['p'] <= p]
        if results_df.shape[0] == 0:
            results_df = results_df_raw[results_df_raw['p'] <= p + 0.05]
        # 排序

        results_df = results_df.reindex(results_df.HR.abs().sort_values(ascending=False).index)
        if top_k is not None:
            results_df = results_df.head(top_k)
        return [{
            'selected_features': results_df['gene'].tolist(),
            'importance': results_df.HR.abs().tolist(),
            'name': 'UnivariateCox',
            'type': 'selector',
        }]

    def _selector_default_cox(self, expr_df: pd.DataFrame, survival_df: pd.DataFrame, penalizer: float = 0.1, top_k: int = 20, l1_ratio: float = 0):
        # 确保样本顺序一致
        expr_df = expr_df.loc[survival_df.index]

        # 将表达矩阵和生存数据合并
        df = pd.concat([survival_df, expr_df], axis=1)

        cph = CoxPHFitter(penalizer=penalizer, l1_ratio=l1_ratio)
        if l1_ratio == 0:
            name = 'RidgeCox'
        elif l1_ratio == 1:
            name = 'LassoCox'
        else:
            name = f'EnetCox[L1={l1_ratio}]'

        try:
            cph.fit(df, duration_col="time", event_col="status")
        except Exception as e:
            return [{
                'selected_features': [],
                'importance': [],
                'name': name,
                'type': 'selector'
            }]

        coef_df = cph.params_.to_frame(name="coef")
        coef_df["abs_coef"] = coef_df["coef"].abs()
        # 只保留非零系数的基因
        coef_df = coef_df[coef_df["coef"] != 0]
        coef_df = coef_df.sort_values("abs_coef", ascending=False)

        if top_k is not None:
            coef_df = coef_df.head(top_k)

        return [{
            'selected_features': coef_df.index.tolist(),
            'importance': coef_df["abs_coef"].tolist(),
            'name': name,
            'type': 'selector',
        }]

    def _selector_lasso_cox(self, expr_df: pd.DataFrame, survival_df: pd.DataFrame, penalizer: float = 0.1, top_k: int = 20):
        results = self._selector_default_cox(expr_df, survival_df, penalizer, top_k, 1)
        return results

    def _selector_ridge_cox(self, expr_df: pd.DataFrame, survival_df: pd.DataFrame, penalizer: float = 0.1, top_k: int = 20):
        results = self._selector_default_cox(expr_df, survival_df, penalizer, top_k, 0)
        return results

    def _selector_multi_cox(self, expr_df: pd.DataFrame, survival_df: pd.DataFrame, penalizer: float = 0.1, top_k: int = 20, l1_ratio=None):
        if l1_ratio is not None:
            res = self._selector_default_cox(expr_df, survival_df, penalizer, top_k, l1_ratio)
        else:
            res = []
            for i in range(1, 10):
                l1_ratio = i / 10
                results = self._selector_default_cox(expr_df, survival_df, penalizer, top_k, l1_ratio)
                res.extend(results)
        return res

    def _selector_rsf(self, expr_df: pd.DataFrame,
                      survival_df: pd.DataFrame,
                      top_k: int = 20,
                      n_estimators=1000,
                      min_samples_split=10,
                      min_samples_leaf=5,
                      max_features="sqrt",
                      random_state=42
                      ):
        """
        使用随机生存森林（RSF）进行特征筛选。

        参数
        ----
        expr_df : pd.DataFrame
            基因表达矩阵，行名为样本，列名为基因。
        survival_df : pd.DataFrame
            生存信息，行名为样本，必须包含 'time' 和 'status' 列。
            - time: 生存时间
            - status: 结局(1=事件, 0=删失)
        n_estimators : int
            树的数量，越多越稳定。
        max_features : str or int
            每棵树使用的特征数，支持 "sqrt", "log2", 或具体数量。
        top_k : int
            选择前k个基因，按特征重要性降序。

        返回
        ----
        list
            包含筛选结果的字典：
            {
                'selected_features': 选中的基因列表,
                'importance': 特征重要性列表,
                'name': 'RSF',
                'type': 'selector'
            }
        """
        # 确保样本顺序一致
        expr_df = expr_df.loc[survival_df.index]

        # 构造生存对象
        y = Surv.from_dataframe(event="status", time="time", data=survival_df)
        X = expr_df.values
        features = expr_df.columns

        rsf = RandomSurvivalForest(
            n_estimators=n_estimators,
            max_features=max_features,
            n_jobs=-1,
            random_state=random_state,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
        )
        rsf.fit(X, y)

        # 没有实现这个函数
        # importance = rsf.feature_importances_
        perm_importance = permutation_importance(
            estimator=rsf,
            X=X,
            y=y,
            n_repeats=10,  # 重复次数
            random_state=random_state,
            scoring=c_index_scorer  # 生存分析常用损失函数
        )

        # 提取重要性分数
        importance = perm_importance.importances_mean

        importance_df = pd.DataFrame({
            "gene": features,
            "importance": importance
        }).sort_values("importance", ascending=False)

        if top_k is not None:
            importance_df = importance_df.head(top_k)

        return [{
            'selected_features': importance_df['gene'].tolist(),
            'importance': importance_df['importance'].tolist(),
            'name': 'RSF',
            'type': 'selector',
        }]

    def _selector_GBSA(self, expr_df: pd.DataFrame,
                       survival_df: pd.DataFrame,
                       learning_rate: float = 0.1,
                       n_estimators: int = 1000,
                       max_depth: int = 3,
                       top_k: int = 20,
                       max_features='sqrt',
                       min_samples_split=10,
                       min_samples_leaf=5,
                       dropout_rate=0.1,
                       random_state=42
                       ):
        """
        使用梯度提升生存树（GBST, Gradient Boosted Survival Trees）进行特征筛选。

        参数
        ----
        expr_df : pd.DataFrame
            基因表达矩阵，行名为样本，列名为基因。
        survival_df : pd.DataFrame
            生存信息，行名为样本，必须包含 'time' 和 'status' 列。
            - time: 生存时间
            - status: 结局(1=事件, 0=删失)
        learning_rate : float
            学习率，控制每次 boosting 的步长。
        n_estimators : int
            提升迭代次数（树的数量）。
        max_depth : int
            单棵树的最大深度，控制模型复杂度。
        top_k : int
            选择前k个基因，按特征重要性降序。

        返回
        ----
        list
            包含筛选结果的字典：
            {
                'selected_features': 选中的基因列表,
                'importance': 特征重要性列表,
                'name': 'GBST',
                'type': 'selector'
            }
        """
        # 确保样本顺序一致
        expr_df = expr_df.loc[survival_df.index]

        # 构造生存对象
        y = Surv.from_dataframe(event="status", time="time", data=survival_df)
        X = expr_df.values
        features = expr_df.columns

        # 拟合梯度提升生存树
        gbst = GradientBoostingSurvivalAnalysis(
            learning_rate=learning_rate,
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            max_features=max_features,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            dropout_rate=dropout_rate,
        )
        gbst.fit(X, y)

        importance = gbst.feature_importances_
        importance_df = pd.DataFrame({
            "gene": features,
            "importance": importance
        }).sort_values("importance", ascending=False)

        if top_k is not None:
            importance_df = importance_df.head(top_k)

        return [{
            'selected_features': importance_df['gene'].tolist(),
            'importance': importance_df['importance'].tolist(),
            'name': 'GBSA',
            'type': 'selector',
        }]

    def _selector_pls_cox(self, expr_df: pd.DataFrame, survival_df: pd.DataFrame,
                          n_components: int = 5, top_k: int = 20):
        """
        使用PLS-Cox回归（plsRcox）进行特征筛选。

        参数
        ----
        expr_df : pd.DataFrame
            基因表达矩阵，行名为样本，列名为基因。
        survival_df : pd.DataFrame
            生存信息，行名为样本，必须包含 'time' 和 'status' 列。
            - time: 生存时间
            - status: 结局(1=事件, 0=删失)
        n_components : int
            PLS提取的潜在成分数量。
        top_k : int
            选择前k个基因，按PLS权重的绝对值排序。

        返回
        ----
        list
            包含筛选结果的字典：
            {
                'selected_features': 选中的基因列表,
                'importance': 特征重要性列表,
                'name': 'PLS-Cox',
                'type': 'selector'
            }
        """
        # 确保样本顺序一致
        expr_df = expr_df.loc[survival_df.index]
        X = expr_df.values
        y = survival_df[["time", "status"]]

        # 1. 用PLS提取主成分
        pls = PLSRegression(n_components=n_components)
        pls.fit(X, y)  # y可以是二维，PLS只看相关性

        # 2. 拿到PLS成分作为新特征，拟合Cox
        X_pls = pls.transform(X)
        df_pls = pd.DataFrame(X_pls, index=expr_df.index,
                              columns=[f"PLS{i + 1}" for i in range(n_components)])
        df_all = pd.concat([survival_df, df_pls], axis=1)

        cph = CoxPHFitter()
        cph.fit(df_all, duration_col="time", event_col="status")

        # 3. 计算每个基因的重要性：取PLS权重的绝对值（可选乘以Cox系数）
        weights = np.abs(pls.x_weights_)  # shape: (n_features, n_components)
        # 结合Cox模型系数做加权求和，让特征重要性更符合风险方向
        cox_coefs = cph.params_.values  # 每个成分的系数
        importance = np.dot(weights, np.abs(cox_coefs))

        importance_df = pd.DataFrame({
            "gene": expr_df.columns,
            "importance": importance
        }).sort_values("importance", ascending=False)

        if top_k is not None:
            importance_df = importance_df.head(top_k)

        return [{
            'selected_features': importance_df['gene'].tolist(),
            'importance': importance_df['importance'].tolist(),
            'name': 'PLSCox',
            'type': 'selector',
        }]

