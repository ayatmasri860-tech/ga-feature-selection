"""
Traditional Feature Selection Methods
Implements statistical techniques for comparison with GA
"""

import numpy as np
from sklearn.feature_selection import (
    SelectKBest, 
    chi2, 
    f_classif, 
    mutual_info_classif,
    RFE,
    SelectFromModel
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LassoCV
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from scipy.stats import pearsonr
import logging
from typing import List, Dict, Tuple
import time

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TraditionalFeatureSelector:
    """
    Implements various traditional feature selection methods
    """
    
    def __init__(self, model=None, random_state=42):
        """
        Initialize selector
        
        Args:
            model: ML model for evaluation
            random_state: Random seed
        """
        self.model = model if model else RandomForestClassifier(n_estimators=50, random_state=random_state)
        self.random_state = random_state
        self.results = {}
        
    def filter_method_correlation(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        feature_names: List[str],
        threshold: float = 0.1
    ) -> Dict:
        """
        Filter method: Pearson correlation with target
        
        Args:
            threshold: Minimum absolute correlation to keep feature
            
        Returns:
            Dictionary with selected features and scores
        """
        start_time = time.time()
        correlations = []
        
        for i in range(X_train.shape[1]):
            try:
                corr, _ = pearsonr(X_train[:, i], y_train)
                correlations.append(abs(corr))
            except:
                correlations.append(0.0)
        
        correlations = np.array(correlations)
        selected_indices = np.where(correlations >= threshold)[0]
        selected_features = [feature_names[i] for i in selected_indices]
        
        elapsed_time = time.time() - start_time
        
        logger.info(f"Correlation: Selected {len(selected_features)} features in {elapsed_time:.2f}s")
        
        return {
            'method': 'Correlation',
            'selected_features': selected_features,
            'selected_indices': selected_indices.tolist(),
            'num_features': len(selected_features),
            'scores': correlations.tolist(),
            'elapsed_time': elapsed_time
        }
    
    def filter_method_chi2(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        feature_names: List[str],
        k: int = 10
    ) -> Dict:
        """
        Filter method: Chi-squared test
        
        Args:
            k: Number of top features to select
            
        Returns:
            Dictionary with selected features and scores
        """
        start_time = time.time()
        
        # Ensure non-negative values for chi2
        X_positive = X_train - X_train.min() + 1e-10
        
        selector = SelectKBest(chi2, k=min(k, X_train.shape[1]))
        selector.fit(X_positive, y_train)
        
        selected_indices = selector.get_support(indices=True)
        selected_features = [feature_names[i] for i in selected_indices]
        
        elapsed_time = time.time() - start_time
        
        logger.info(f"Chi2: Selected {len(selected_features)} features in {elapsed_time:.2f}s")
        
        return {
            'method': 'Chi-Squared',
            'selected_features': selected_features,
            'selected_indices': selected_indices.tolist(),
            'num_features': len(selected_features),
            'scores': selector.scores_.tolist(),
            'elapsed_time': elapsed_time
        }
    
    def filter_method_anova(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        feature_names: List[str],
        k: int = 10
    ) -> Dict:
        """
        Filter method: ANOVA F-test
        
        Args:
            k: Number of top features to select
            
        Returns:
            Dictionary with selected features and scores
        """
        start_time = time.time()
        
        selector = SelectKBest(f_classif, k=min(k, X_train.shape[1]))
        selector.fit(X_train, y_train)
        
        selected_indices = selector.get_support(indices=True)
        selected_features = [feature_names[i] for i in selected_indices]
        
        elapsed_time = time.time() - start_time
        
        logger.info(f"ANOVA: Selected {len(selected_features)} features in {elapsed_time:.2f}s")
        
        return {
            'method': 'ANOVA F-test',
            'selected_features': selected_features,
            'selected_indices': selected_indices.tolist(),
            'num_features': len(selected_features),
            'scores': selector.scores_.tolist(),
            'elapsed_time': elapsed_time
        }
    
    def filter_method_mutual_info(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        feature_names: List[str],
        k: int = 10
    ) -> Dict:
        """
        Filter method: Mutual Information
        
        Args:
            k: Number of top features to select
            
        Returns:
            Dictionary with selected features and scores
        """
        start_time = time.time()
        
        selector = SelectKBest(mutual_info_classif, k=min(k, X_train.shape[1]))
        selector.fit(X_train, y_train)
        
        selected_indices = selector.get_support(indices=True)
        selected_features = [feature_names[i] for i in selected_indices]
        
        elapsed_time = time.time() - start_time
        
        logger.info(f"Mutual Info: Selected {len(selected_features)} features in {elapsed_time:.2f}s")
        
        return {
            'method': 'Mutual Information',
            'selected_features': selected_features,
            'selected_indices': selected_indices.tolist(),
            'num_features': len(selected_features),
            'scores': selector.scores_.tolist(),
            'elapsed_time': elapsed_time
        }
    
    def wrapper_method_rfe(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        feature_names: List[str],
        n_features: int = 10
    ) -> Dict:
        """
        Wrapper method: Recursive Feature Elimination
        
        Args:
            n_features: Number of features to select
            
        Returns:
            Dictionary with selected features and rankings
        """
        start_time = time.time()
        
        selector = RFE(self.model, n_features_to_select=min(n_features, X_train.shape[1]))
        selector.fit(X_train, y_train)
        
        selected_indices = selector.get_support(indices=True)
        selected_features = [feature_names[i] for i in selected_indices]
        
        elapsed_time = time.time() - start_time
        
        logger.info(f"RFE: Selected {len(selected_features)} features in {elapsed_time:.2f}s")
        
        return {
            'method': 'RFE (Recursive Feature Elimination)',
            'selected_features': selected_features,
            'selected_indices': selected_indices.tolist(),
            'num_features': len(selected_features),
            'rankings': selector.ranking_.tolist(),
            'elapsed_time': elapsed_time
        }
    
    def embedded_method_lasso(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        feature_names: List[str]
    ) -> Dict:
        """
        Embedded method: Lasso (L1 regularization)
        
        Returns:
            Dictionary with selected features
        """
        start_time = time.time()
        
        try:
            lasso = LassoCV(cv=5, random_state=self.random_state, max_iter=5000)
            selector = SelectFromModel(lasso)
            selector.fit(X_train, y_train)
            
            selected_indices = selector.get_support(indices=True)
            selected_features = [feature_names[i] for i in selected_indices]
            
            elapsed_time = time.time() - start_time
            
            logger.info(f"Lasso: Selected {len(selected_features)} features in {elapsed_time:.2f}s")
            
            return {
                'method': 'Lasso (L1 Regularization)',
                'selected_features': selected_features,
                'selected_indices': selected_indices.tolist(),
                'num_features': len(selected_features),
                'elapsed_time': elapsed_time
            }
        except Exception as e:
            logger.error(f"Lasso failed: {str(e)}")
            return {
                'method': 'Lasso (L1 Regularization)',
                'selected_features': [],
                'selected_indices': [],
                'num_features': 0,
                'elapsed_time': time.time() - start_time,
                'error': str(e)
            }
    
    def embedded_method_random_forest(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        feature_names: List[str],
        threshold: str = 'mean'
    ) -> Dict:
        """
        Embedded method: Random Forest Feature Importance
        
        Args:
            threshold: Importance threshold ('mean', 'median', or numeric value)
            
        Returns:
            Dictionary with selected features
        """
        start_time = time.time()
        
        rf = RandomForestClassifier(n_estimators=100, random_state=self.random_state)
        rf.fit(X_train, y_train)
        
        importances = rf.feature_importances_
        
        if threshold == 'mean':
            threshold_val = np.mean(importances)
        elif threshold == 'median':
            threshold_val = np.median(importances)
        else:
            threshold_val = float(threshold)
        
        selected_indices = np.where(importances >= threshold_val)[0]
        selected_features = [feature_names[i] for i in selected_indices]
        
        elapsed_time = time.time() - start_time
        
        logger.info(f"Random Forest: Selected {len(selected_features)} features in {elapsed_time:.2f}s")
        
        return {
            'method': 'Random Forest Importance',
            'selected_features': selected_features,
            'selected_indices': selected_indices.tolist(),
            'num_features': len(selected_features),
            'importances': importances.tolist(),
            'elapsed_time': elapsed_time
        }
    
    def evaluate_method(
        self,
        selected_indices: List[int],
        X_train: np.ndarray,
        X_test: np.ndarray,
        y_train: np.ndarray,
        y_test: np.ndarray
    ) -> Dict:
        """
        Evaluate performance with selected features
        
        Returns:
            Dictionary with performance metrics
        """
        if len(selected_indices) == 0:
            return {
                'accuracy': 0.0,
                'precision': 0.0,
                'recall': 0.0,
                'f1_score': 0.0
            }
        
        X_train_selected = X_train[:, selected_indices]
        X_test_selected = X_test[:, selected_indices]
        
        self.model.fit(X_train_selected, y_train)
        y_pred = self.model.predict(X_test_selected)
        
        return {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, average='weighted', zero_division=0),
            'recall': recall_score(y_test, y_pred, average='weighted', zero_division=0),
            'f1_score': f1_score(y_test, y_pred, average='weighted', zero_division=0)
        }
    
    def compare_all_methods(
        self,
        X_train: np.ndarray,
        X_test: np.ndarray,
        y_train: np.ndarray,
        y_test: np.ndarray,
        feature_names: List[str],
        k: int = 10
    ) -> Dict:
        """
        Run all methods and compare results
        
        Returns:
            Dictionary with all results
        """
        results = {}
        
        methods = [
            ('anova', lambda: self.filter_method_anova(X_train, y_train, feature_names, k)),
            ('mutual_info', lambda: self.filter_method_mutual_info(X_train, y_train, feature_names, k)),
            ('rfe', lambda: self.wrapper_method_rfe(X_train, y_train, feature_names, k)),
            ('random_forest', lambda: self.embedded_method_random_forest(X_train, y_train, feature_names))
        ]
        
        for method_name, method_func in methods:
            try:
                result = method_func()
                metrics = self.evaluate_method(
                    result['selected_indices'],
                    X_train, X_test, y_train, y_test
                )
                result['metrics'] = metrics
                results[method_name] = result
            except Exception as e:
                logger.error(f"Method {method_name} failed: {str(e)}")
                results[method_name] = {'error': str(e)}
        
        return results


if __name__ == "__main__":
    print("Traditional Feature Selection Methods Ready")