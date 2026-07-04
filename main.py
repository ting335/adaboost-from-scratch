import numpy as np
import os
import sys

# ======================= 基分类器实现 =======================
class LogisticRegression:
    """带权重的对数几率回归（二分类，标签为 ±1）"""
    def __init__(self, lr=0.5, max_iter=1500, tol=1e-5):
        self.lr = lr
        self.max_iter = max_iter
        self.tol = tol
        self.w = None
        self.b = 0.0
        self.mean = None
        self.std = None

    def fit(self, X, y, sample_weight):
        n_samples, n_features = X.shape

        # 加权标准化：计算加权均值和标准差
        total_w = np.sum(sample_weight)
        self.mean = np.average(X, axis=0, weights=sample_weight)
        variance = np.average((X - self.mean) ** 2, axis=0, weights=sample_weight)
        self.std = np.sqrt(variance) + 1e-8  # 防止除零
        X_scaled = (X - self.mean) / self.std

        # 初始化参数
        self.w = np.zeros(n_features)
        self.b = 0.0

        # 梯度下降（含学习率衰减）
        for it in range(self.max_iter):
            margin = y * (X_scaled @ self.w + self.b)
            # 数值稳定
            sigmoid_neg = 1.0 / (1.0 + np.exp(np.clip(margin, -500, 500)))
            grad_w = -X_scaled.T @ (sample_weight * y * sigmoid_neg)
            grad_b = -np.sum(sample_weight * y * sigmoid_neg)

            # 自适应学习率：随迭代逐步减小
            current_lr = self.lr / (1.0 + 0.0005 * it)

            self.w -= current_lr * grad_w
            self.b -= current_lr * grad_b

            if np.linalg.norm(grad_w) + np.abs(grad_b) < self.tol:
                break

    def predict(self, X):
        # 预测时也要用相同的标准化
        X_scaled = (X - self.mean) / self.std
        return np.sign(X_scaled @ self.w + self.b)


class DecisionStump:
    """高效决策树桩（排序+前缀和，正确加权错误率）"""
    def __init__(self):
        self.feature_idx = None
        self.threshold = None
        self.polarity = 1

    def fit(self, X, y, sample_weight):
        n_samples, n_features = X.shape
        best_error = float('inf')
        best_feat, best_thr, best_pol = 0, 0, 1

        total_weight = np.sum(sample_weight)

        for feat in range(n_features):
            x = X[:, feat]
            sorted_idx = np.argsort(x)
            x_sorted = x[sorted_idx]
            y_sorted = y[sorted_idx]
            w_sorted = sample_weight[sorted_idx]

            # 前缀和：累计权重、累计正样本权重
            left_weights = np.zeros(n_samples + 1)
            left_pos_weights = np.zeros(n_samples + 1)
            for i in range(1, n_samples + 1):
                left_weights[i] = left_weights[i-1] + w_sorted[i-1]
                left_pos_weights[i] = left_pos_weights[i-1] + (
                    w_sorted[i-1] if y_sorted[i-1] == 1 else 0.0)

            total_pos = left_pos_weights[-1]

            for i in range(1, n_samples):
                if x_sorted[i-1] == x_sorted[i]:
                    continue  # 值相等不产生新阈值
                threshold = (x_sorted[i-1] + x_sorted[i]) / 2.0

                left_w = left_weights[i]
                left_pos = left_pos_weights[i]
                left_neg = left_w - left_pos

                right_w = total_weight - left_w
                right_pos = total_pos - left_pos
                right_neg = right_w - right_pos

                # 极性1: 左侧预测+1，右侧预测-1 → 错误 = 左侧真实-1的权重 + 右侧真实+1的权重
                err1 = left_neg + right_pos
                # 极性2: 左侧预测-1，右侧预测+1 → 错误 = 左侧真实+1的权重 + 右侧真实-1的权重
                err2 = left_pos + right_neg

                if err1 < best_error:
                    best_error = err1
                    best_feat, best_thr, best_pol = feat, threshold, 1
                if err2 < best_error:
                    best_error = err2
                    best_feat, best_thr, best_pol = feat, threshold, -1

        self.feature_idx = best_feat
        self.threshold = best_thr
        self.polarity = best_pol

        if best_error == float('inf'):
            # 万一数据无法分裂（所有特征值恒定），回退到中位数
            self.feature_idx = 0
            self.threshold = np.median(X[:, 0])
            self.polarity = 1
            return 0.5
        return best_error

    def predict(self, X):
        values = X[:, self.feature_idx]
        if self.polarity == 1:
            return np.where(values <= self.threshold, 1, -1)
        else:
            return np.where(values <= self.threshold, -1, 1)


# ======================= AdaBoost 算法 =======================
class AdaBoost:
    def __init__(self, base_learner_type, T=100):
        """
        base_learner_type: 0 → 对数几率回归, 1 → 决策树桩
        T: 基分类器最大数目
        """
        self.base_learner_type = base_learner_type
        self.T = T
        self.alphas = []      # 各基分类器权重
        self.models = []      # 基分类器对象列表

    def fit(self, X, y):
        n_samples = X.shape[0]
        D = np.ones(n_samples) / n_samples   # 初始权重分布

        for t in range(self.T):
            print(f"Training round {t+1}/{self.T}...", end=' ', flush=True)

            # 1. 训练当前基分类器
            if self.base_learner_type == 0:
                model = LogisticRegression()
            else:
                model = DecisionStump()
            model.fit(X, y, D)

            # 2. 预测并计算加权错误率
            pred = model.predict(X)
            incorrect = (pred != y).astype(float)
            epsilon = np.dot(D, incorrect)

            # 如果错误率 ≥0.5，翻转分类器以保证弱学习性
            if epsilon >= 0.5:
                epsilon = 1.0 - epsilon
                if not hasattr(model, 'flip'):
                    model.flip = False
                model.flip = not model.flip

            # 计算当前基分类器的集成权重
            if epsilon <= 0:
                alpha = 10.0    # 完美分类器，赋予较大权重
            else:
                alpha = 0.5 * np.log((1.0 - epsilon) / epsilon)

            self.alphas.append(alpha)
            self.models.append(model)

            # 3. 更新样本权重
            if hasattr(model, 'flip') and model.flip:
                pred = -pred
            D = D * np.exp(-alpha * y * pred)
            D /= np.sum(D)

        print("\nAdaBoost training completed.")

    def predict(self, X, T=None):
        """使用前 T 个基分类器进行预测，T=None 则使用全部"""
        if T is None:
            T = len(self.alphas)
        T = min(T, len(self.alphas))

        final_score = np.zeros(X.shape[0])
        for t in range(T):
            pred = self.models[t].predict(X)
            if hasattr(self.models[t], 'flip') and self.models[t].flip:
                pred = -pred
            final_score += self.alphas[t] * pred
        return np.sign(final_score)


# ======================= 数据处理与交叉验证 =======================
def load_data(data_path, target_path):
    """加载数据，X 保持不变，y_raw 为原始标签，y 转为 ±1"""
    X = np.loadtxt(data_path, delimiter=',')
    y_raw = np.loadtxt(target_path, delimiter=',')
    # 若原始标签带有 0，则映射为 ±1
    if np.any(y_raw == 0):
        y = 2 * y_raw - 1
    else:
        y = y_raw.copy()
    return X, y, y_raw


def kfold_split(n, k=10, shuffle=True, seed=42):
    """生成 k 折交叉验证的索引划分"""
    rng = np.random.default_rng(seed)
    indices = np.arange(n)
    if shuffle:
        rng.shuffle(indices)
    fold_sizes = np.full(k, n // k, dtype=int)
    fold_sizes[:n % k] += 1
    current = 0
    splits = []
    for size in fold_sizes:
        test_idx = indices[current:current + size]
        train_idx = np.setdiff1d(indices, test_idx, assume_unique=True)
        splits.append((train_idx, test_idx))
        current += size
    return splits


# ======================= 主函数 =======================
def main():
    if len(sys.argv) != 4:
        print("Usage: python main.py <data.csv> <targets.csv> <base_learner_type>")
        print("  base_learner_type: 0 for Logistic Regression, 1 for Decision Stump")
        sys.exit(1)

    data_path = sys.argv[1]
    target_path = sys.argv[2]
    base_type = int(sys.argv[3])

    X, y, y_raw = load_data(data_path, target_path)
    n_samples = X.shape[0]

    # 指定的基分类器数量
    T_list = [1, 5, 10, 100]
    max_T = max(T_list)

    # 10 折划分
    folds = kfold_split(n_samples, k=10)

    # 创建输出文件夹
    output_dir = 'experiments'
    os.makedirs(output_dir, exist_ok=True)

    for fold_idx, (train_idx, test_idx) in enumerate(folds, start=1):
        X_train, y_train = X[train_idx], y[train_idx]
        X_test = X[test_idx]

        # 训练最大 T 的 AdaBoost（内部会保存所有中间模型）
        ada = AdaBoost(base_learner_type=base_type, T=max_T)
        ada.fit(X_train, y_train)

        # 为每个 T 生成测试集预测文件
        for T in T_list:
            pred_test = ada.predict(X_test, T=T)
            # 输出标签与原始格式一致：若原标签含 0 则输出 0/1，否则输出 ±1
            if np.any(y_raw == 0):
                pred_labels = ((pred_test + 1) // 2).astype(int)
            else:
                pred_labels = pred_test.astype(int)

            # 测试样本在原始数据集中的编号（从1开始）
            sample_ids = test_idx + 1

            filename = f"base{T}_fold{fold_idx}.csv"
            filepath = os.path.join(output_dir, filename)
            np.savetxt(filepath, np.column_stack((sample_ids, pred_labels)),
                       fmt='%d', delimiter=',', header='', comments='')

    print("All prediction files generated successfully.")

if __name__ == '__main__':
    main()