import numpy as np
from sklearn.cluster import KMeans, DBSCAN
from scipy.optimize import fsolve
from scipy.stats import norm
import matplotlib.pyplot as plt

# Data generation
def generate_data(n):
    np.random.seed(70)
    n_healthy = n // 2
    n_diabetic = n - n_healthy
    healthy = np.random.normal(80, 20, n_healthy)
    diabetic = np.random.normal(220, 50, n_diabetic)
    X = np.concatenate([healthy, diabetic])
    y_true = np.concatenate([np.zeros(n_healthy), np.ones(n_diabetic)])
    return X, y_true 

# Gaussian PDF
def gaussian_pdf(X,mean,var):
        coefficient = 1 / np.sqrt(2 * np.pi * var)
        exponent = -((X - mean) ** 2) / (2 * var)
        return coefficient * np.exp(exponent)
# Creating the GMM class
        
class GMM:   
    def __init__(self, max_iter=100, tol=1e-6):
        self.max_iter = max_iter
        self.tol = tol
        self.means = None
        self.variances = None
        self.weights = None
        self.threshold = None
        self.labels_ = None
    def fit(self, X):
        X = X.flatten()
        n_samples = len(X)
        self.means = np.random.choice(X, size=2, replace=False)
        self.variances = np.array([X.var()] * 2)
        self.weights = np.array([0.5, 0.5])
        prev_means = np.zeros(2)      
        for _ in range(self.max_iter):
            # E-step
            resp = np.zeros((n_samples, 2))
            for k in range(2):
                resp[:, k] = self.weights[k] * gaussian_pdf(X, self.means[k], self.variances[k])
            resp_sum = resp.sum(axis=1, keepdims=True)
            resp /= resp_sum            
            # M-step
            Nk = resp.sum(axis=0)
            self.weights = Nk / n_samples
            self.means = np.array([(resp[:, k] * X).sum() / Nk[k] for k in range(2)])
            self.variances = np.array([(resp[:, k] * (X - self.means[k])**2).sum() / Nk[k] for k in range(2)])            
            if np.linalg.norm(self.means - prev_means) < self.tol:
                break
            prev_means = self.means.copy()        
        # Assignin the labels
        final_resp = np.zeros((n_samples, 2))
        for k in range(2):
            final_resp[:, k] = self.weights[k] * gaussian_pdf(X, self.means[k], self.variances[k])
        self.labels_ = np.argmax(final_resp, axis=1)        
        # Computing threshold (corrected equation function)
        def equation(x):
            return (self.weights[0] * norm.pdf(x, self.means[0], np.sqrt(self.variances[0])) -
                   self.weights[1] * norm.pdf(x, self.means[1], np.sqrt(self.variances[1])))  # Properly closed
        x0 = (self.means[0] + self.means[1]) / 2
        self.threshold = fsolve(equation, x0)[0]
        return self

# DBSCAN
def run_dbscan(X, eps=30, min_samples=5):
  
    dbscan = DBSCAN(eps=eps, min_samples=min_samples)
    labels = dbscan.fit_predict(X.reshape(-1, 1))
    unique_labels = set(labels) - {-1}
    threshold = None
    if len(unique_labels) >= 2:
        cluster_means = [(label, X[labels == label].mean()) for label in unique_labels]
        sorted_clusters = sorted(cluster_means, key=lambda x: x[1])

        lower_cluster = sorted_clusters[0][0]
        higher_cluster = sorted_clusters[1][0]
        lower_max = X[labels == lower_cluster].max()
        higher_min = X[labels == higher_cluster].min()
        threshold = (lower_max + higher_min) / 2
    return labels, threshold

def plot_dbscan(X, labels, threshold, ax):

    unique_labels = sorted(set(labels) - {-1})
    colors = ['tab:blue', 'tab:orange', 'tab:green', 'tab:purple', 'tab:brown']

    for i, label in enumerate(unique_labels):
        ax.hist(X[labels == label], bins=20, alpha=0.7,
                color=colors[i % len(colors)], label=f'Cluster {label}')   
    if -1 in labels:
        ax.hist(X[labels == -1], bins=20, alpha=0.5, color='gray', label='Noise')
    if threshold is not None:
        ax.axvline(threshold, color='green', linestyle='--', label=f'DBSCAN ({threshold:.1f})')
    else:
        print("Insufficient clusters found by DBSCAN")
    ax.axvline(126, color='red', linestyle='--', label='Clinical (126)')
    ax.set_title('DBSCAN Clustering')
    ax.legend()
# Applying clustering algorithms and visualization
sample_sizes = [20, 50, 100]
for n in sample_sizes:
    X, y_true = generate_data(n)
    
    # K-means
    kmeans = KMeans(n_clusters=2, random_state=42).fit(X.reshape(-1, 1))
    kmeans_centers = np.sort(kmeans.cluster_centers_.flatten())
    kmeans_threshold = kmeans_centers.mean()
    
    # GMM
    gmm = GMM().fit(X.reshape(-1, 1))
    gmm_threshold = gmm.threshold

    # DBSCAN
    labels, dbscan_threshold = run_dbscan(X)
    
    # Visualization
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    axes = axes.ravel()
    
    # Original data
    axes[0].hist(X, bins=20, alpha=0.7, color='blue', density=True)
    axes[0].axvline(126, color='red', linestyle='--', label='Clinical (126)')
    axes[0].set_title(f'Original Data (n={n})')
    axes[0].legend()
    
    # K-means clusters
    for cluster in [0, 1]:
        axes[1].hist(X[kmeans.labels_ == cluster], bins=20, alpha=0.7, label=f'Cluster {cluster}')
    axes[1].axvline(kmeans_threshold, color='green', linestyle='--', label=f'K-means ({kmeans_threshold:.1f})')
    axes[1].axvline(126, color='red', linestyle='--')
    axes[1].set_title('K-means Clustering')
    axes[1].legend()

    # DBSCAN
    plot_dbscan(X, labels, dbscan_threshold, axes[2])
    
    # GMM clusters
    for cluster in [0, 1]:
        axes[3].hist(X[gmm.labels_ == cluster], bins=20, alpha=0.7, label=f'Cluster {cluster}')
    axes[3].axvline(gmm_threshold, color='green', linestyle='--', label=f'GMM ({gmm_threshold:.1f})')
    axes[3].axvline(126, color='red', linestyle='--')
    axes[3].set_title('GMM Clustering')
    axes[3].legend()
    
    plt.tight_layout()
    plt.show()