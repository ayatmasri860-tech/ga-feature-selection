"""
Data Processor Module for GA Feature Selection
Handles data loading, preprocessing, and validation
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataProcessor:
    """
    Handles all data preprocessing operations for feature selection
    """
    
    def __init__(self, test_size=0.2, random_state=42):
        self.test_size = test_size
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_names = None
        self.target_name = None
        
    def load_data(self, filepath, target_column):
        """
        Load dataset from various formats
        
        Args:
            filepath: Path to dataset file
            target_column: Name of target variable column
            
        Returns:
            DataFrame with loaded data
        """
        try:
            if filepath.endswith('.csv'):
                df = pd.read_csv(filepath)
            elif filepath.endswith('.xlsx') or filepath.endswith('.xls'):
                df = pd.read_excel(filepath)
            elif filepath.endswith('.json'):
                df = pd.read_json(filepath)
            else:
                raise ValueError("Unsupported file format. Use CSV, Excel, or JSON.")
            
            logger.info(f"Loaded dataset with shape: {df.shape}")
            logger.info(f"Features: {df.shape[1]-1}, Samples: {df.shape[0]}")
            
            self.target_name = target_column
            self.feature_names = [col for col in df.columns if col != target_column]
            
            return df
            
        except Exception as e:
            logger.error(f"Error loading data: {str(e)}")
            raise
    
    def analyze_data(self, df):
        """
        Perform initial data analysis
        
        Returns:
            Dictionary with data statistics
        """
        analysis = {
            'shape': df.shape,
            'missing_values': df.isnull().sum().to_dict(),
            'data_types': df.dtypes.to_dict(),
            'numeric_features': df.select_dtypes(include=[np.number]).columns.tolist(),
            'categorical_features': df.select_dtypes(include=['object']).columns.tolist(),
            'target_distribution': df[self.target_name].value_counts().to_dict() if self.target_name in df.columns else None
        }
        
        logger.info(f"Numeric features: {len(analysis['numeric_features'])}")
        logger.info(f"Categorical features: {len(analysis['categorical_features'])}")
        
        return analysis
    
    def handle_missing_values(self, df, strategy='mean'):
        """
        Handle missing values in dataset
        
        Args:
            df: Input DataFrame
            strategy: Imputation strategy ('mean', 'median', 'most_frequent')
            
        Returns:
            DataFrame with imputed values
        """
        df_copy = df.copy()
        
        # Separate numeric and categorical columns
        numeric_cols = df_copy.select_dtypes(include=[np.number]).columns
        categorical_cols = df_copy.select_dtypes(include=['object']).columns
        
        # Impute numeric columns
        if len(numeric_cols) > 0:
            num_imputer = SimpleImputer(strategy=strategy)
            df_copy[numeric_cols] = num_imputer.fit_transform(df_copy[numeric_cols])
        
        # Impute categorical columns
        if len(categorical_cols) > 0:
            cat_imputer = SimpleImputer(strategy='most_frequent')
            df_copy[categorical_cols] = cat_imputer.fit_transform(df_copy[categorical_cols])
        
        logger.info("Missing values handled successfully")
        return df_copy
    
    def encode_categorical(self, df):
        """
        Encode categorical variables
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with encoded categorical variables
        """
        df_copy = df.copy()
        categorical_cols = df_copy.select_dtypes(include=['object']).columns
        
        for col in categorical_cols:
            if col != self.target_name:
                le = LabelEncoder()
                df_copy[col] = le.fit_transform(df_copy[col].astype(str))
                self.label_encoders[col] = le
        
        # Encode target if categorical
        if df_copy[self.target_name].dtype == 'object':
            le = LabelEncoder()
            df_copy[self.target_name] = le.fit_transform(df_copy[self.target_name])
            self.label_encoders[self.target_name] = le
        
        logger.info(f"Encoded {len(categorical_cols)} categorical features")
        return df_copy
    
    def prepare_data(self, df, scale=True):
        """
        Complete data preparation pipeline
        
        Args:
            df: Input DataFrame
            scale: Whether to scale features
            
        Returns:
            X_train, X_test, y_train, y_test, feature_names
        """
        # Handle missing values
        df = self.handle_missing_values(df)
        
        # Encode categorical variables
        df = self.encode_categorical(df)
        
        # Separate features and target
        X = df.drop(columns=[self.target_name])
        y = df[self.target_name]
        
        # Store feature names
        self.feature_names = X.columns.tolist()
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state, stratify=y
        )
        
        # Scale features if requested
        if scale:
            X_train = self.scaler.fit_transform(X_train)
            X_test = self.scaler.transform(X_test)
        else:
            X_train = X_train.values
            X_test = X_test.values
        
        logger.info(f"Data preparation complete. Training set: {X_train.shape}, Test set: {X_test.shape}")
        
        return X_train, X_test, y_train.values, y_test.values, self.feature_names
    
    def get_feature_info(self):
        """
        Get information about features
        
        Returns:
            Dictionary with feature information
        """
        return {
            'feature_names': self.feature_names,
            'num_features': len(self.feature_names) if self.feature_names else 0,
            'target_name': self.target_name
        }


if __name__ == "__main__":
    # Example usage
    processor = DataProcessor()
    
    # Load and prepare data
    # df = processor.load_data('breast_cancer.csv', 'target')
    # analysis = processor.analyze_data(df)
    # X_train, X_test, y_train, y_test, features = processor.prepare_data(df)
    
    print("Data Processor Module Ready")