"""
Data Cleaning Module for Customer Churn Analysis
IBM Data Analyst Project
"""
import pandas as pd
import numpy as np
from typing import Tuple, List, Dict
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')


class DataCleaner:
    """
    Comprehensive data cleaning pipeline for customer churn analysis.
    Handles missing values, outliers, duplicates, and type conversions.
    """
    
    def __init__(self):
        self.cleaning_log = []
        self.original_shape = None
        self.final_shape = None
    
    def load_data(self, filepath: str) -> pd.DataFrame:
        """Load data from CSV file"""
        df = pd.read_csv(filepath)
        self.original_shape = df.shape
        self._log('load', f'Loaded {df.shape[0]} rows, {df.shape[1]} columns')
        return df
    
    def generate_sample_data(self, n_customers: int = 5000) -> pd.DataFrame:
        """Generate sample customer churn dataset"""
        np.random.seed(42)
        
        # Generate customer data
        data = {
            'customer_id': [f'C{i:05d}' for i in range(n_customers)],
            'tenure_months': np.random.randint(1, 72, n_customers),
            'monthly_charges': np.random.uniform(20, 150, n_customers).round(2),
            'total_charges': np.zeros(n_customers),  # Will calculate
            'contract_type': np.random.choice(
                ['Month-to-month', 'One year', 'Two year'], 
                n_customers, 
                p=[0.55, 0.25, 0.20]
            ),
            'payment_method': np.random.choice(
                ['Credit card', 'Bank transfer', 'Electronic check', 'Mailed check'],
                n_customers,
                p=[0.30, 0.25, 0.30, 0.15]
            ),
            'internet_service': np.random.choice(
                ['DSL', 'Fiber optic', 'No'],
                n_customers,
                p=[0.35, 0.45, 0.20]
            ),
            'online_security': np.random.choice(['Yes', 'No', 'No internet'], n_customers),
            'tech_support': np.random.choice(['Yes', 'No', 'No internet'], n_customers),
            'support_tickets': np.random.poisson(1.5, n_customers),
            'monthly_logins': np.random.poisson(10, n_customers),
            'age': np.random.randint(18, 80, n_customers),
            'gender': np.random.choice(['Male', 'Female'], n_customers),
            'partner': np.random.choice(['Yes', 'No'], n_customers),
            'dependents': np.random.choice(['Yes', 'No'], n_customers, p=[0.3, 0.7])
        }
        
        df = pd.DataFrame(data)
        
        # Calculate total charges
        df['total_charges'] = (df['tenure_months'] * df['monthly_charges']).round(2)
        
        # Generate churn based on various factors
        churn_prob = (
            0.05 +  # Base rate
            (df['contract_type'] == 'Month-to-month').astype(float) * 0.15 +
            (df['tenure_months'] < 6).astype(float) * 0.10 +
            (df['support_tickets'] > 3).astype(float) * 0.20 +
            (df['monthly_logins'] < 5).astype(float) * 0.10 +
            (df['payment_method'] == 'Electronic check').astype(float) * 0.05
        )
        churn_prob = churn_prob.clip(0, 0.8)
        df['churned'] = (np.random.random(n_customers) < churn_prob).astype(int)
        
        # Add some missing values for realism
        missing_indices = np.random.choice(n_customers, size=int(n_customers * 0.03), replace=False)
        df.loc[missing_indices[:len(missing_indices)//2], 'total_charges'] = np.nan
        df.loc[missing_indices[len(missing_indices)//2:], 'monthly_logins'] = np.nan
        
        self.original_shape = df.shape
        self._log('generate', f'Generated {df.shape[0]} rows, {df.shape[1]} columns')
        return df
    
    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """Handle missing values with appropriate strategies"""
        missing_before = df.isnull().sum().sum()
        
        # Strategy 1: Fill numeric with median
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if df[col].isnull().any():
                median_val = df[col].median()
                df[col] = df[col].fillna(median_val)
        
        # Strategy 2: Fill categorical with mode
        categorical_cols = df.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            if df[col].isnull().any():
                mode_val = df[col].mode()[0]
                df[col] = df[col].fillna(mode_val)
        
        missing_after = df.isnull().sum().sum()
        self._log('missing_values', f'Filled {missing_before - missing_after} missing values')
        return df
    
    def remove_duplicates(self, df: pd.DataFrame, subset: List[str] = None) -> pd.DataFrame:
        """Remove duplicate rows"""
        duplicates_before = df.duplicated(subset=subset).sum()
        df = df.drop_duplicates(subset=subset, keep='first')
        self._log('duplicates', f'Removed {duplicates_before} duplicate rows')
        return df
    
    def handle_outliers(self, df: pd.DataFrame, 
                        columns: List[str] = None,
                        method: str = 'iqr',
                        threshold: float = 1.5) -> pd.DataFrame:
        """
        Handle outliers using IQR or Z-score method.
        """
        if columns is None:
            columns = df.select_dtypes(include=[np.number]).columns.tolist()
        
        outliers_capped = 0
        
        for col in columns:
            if col in df.columns:
                if method == 'iqr':
                    Q1 = df[col].quantile(0.25)
                    Q3 = df[col].quantile(0.75)
                    IQR = Q3 - Q1
                    lower_bound = Q1 - threshold * IQR
                    upper_bound = Q3 + threshold * IQR
                else:  # z-score
                    mean = df[col].mean()
                    std = df[col].std()
                    lower_bound = mean - threshold * std
                    upper_bound = mean + threshold * std
                
                # Count outliers
                outliers = ((df[col] < lower_bound) | (df[col] > upper_bound)).sum()
                outliers_capped += outliers
                
                # Cap outliers
                df[col] = df[col].clip(lower_bound, upper_bound)
        
        self._log('outliers', f'Capped {outliers_capped} outlier values')
        return df
    
    def convert_types(self, df: pd.DataFrame) -> pd.DataFrame:
        """Convert columns to appropriate data types"""
        conversions = 0
        
        # Convert binary Yes/No to 1/0
        binary_cols = ['partner', 'dependents', 'online_security', 'tech_support']
        for col in binary_cols:
            if col in df.columns:
                df[col] = df[col].map({'Yes': 1, 'No': 0, 'No internet': 0})
                conversions += 1
        
        # Ensure numeric types
        numeric_cols = ['tenure_months', 'monthly_charges', 'total_charges', 
                        'support_tickets', 'monthly_logins', 'age']
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
                conversions += 1
        
        self._log('type_conversion', f'Converted {conversions} columns')
        return df
    
    def create_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create derived features for analysis"""
        # Tenure groups
        df['tenure_group'] = pd.cut(
            df['tenure_months'],
            bins=[0, 12, 24, 48, 72],
            labels=['0-1 year', '1-2 years', '2-4 years', '4+ years']
        )
        
        # Charges per month ratio
        df['charges_ratio'] = df['total_charges'] / (df['tenure_months'] + 1)
        
        # High value customer flag
        df['high_value'] = (df['monthly_charges'] > df['monthly_charges'].quantile(0.75)).astype(int)
        
        # Engagement score
        df['engagement_score'] = (
            df['monthly_logins'] / df['monthly_logins'].max() * 50 +
            (1 - df['support_tickets'] / df['support_tickets'].max()) * 50
        ).round(2)
        
        # At-risk flag
        df['at_risk'] = (
            (df['tenure_months'] < 12) & 
            (df['support_tickets'] >= 2) & 
            (df['monthly_logins'] < df['monthly_logins'].median())
        ).astype(int)
        
        self._log('features', 'Created 5 derived features')
        return df
    
    def clean_pipeline(self, df: pd.DataFrame) -> pd.DataFrame:
        """Run the complete cleaning pipeline"""
        print("Starting data cleaning pipeline...")
        
        df = self.handle_missing_values(df)
        df = self.remove_duplicates(df, subset=['customer_id'])
        df = self.handle_outliers(df, columns=['monthly_charges', 'support_tickets', 'monthly_logins'])
        df = self.convert_types(df)
        df = self.create_features(df)
        
        self.final_shape = df.shape
        
        print("\n" + "="*50)
        print("CLEANING SUMMARY")
        print("="*50)
        print(f"Original: {self.original_shape[0]} rows, {self.original_shape[1]} columns")
        print(f"Final: {self.final_shape[0]} rows, {self.final_shape[1]} columns")
        for log in self.cleaning_log:
            print(f"  - {log['step']}: {log['details']}")
        
        return df
    
    def _log(self, step: str, details: str):
        """Log cleaning step"""
        self.cleaning_log.append({
            'step': step,
            'details': details,
            'timestamp': datetime.now().isoformat()
        })


if __name__ == "__main__":
    cleaner = DataCleaner()
    
    # Generate sample data
    df = cleaner.generate_sample_data(5000)
    
    # Run cleaning pipeline
    df_clean = cleaner.clean_pipeline(df)
    
    # Save cleaned data
    df_clean.to_csv('data/processed/cleaned_data.csv', index=False)
    print(f"\nCleaned data saved to data/processed/cleaned_data.csv")
    print(f"Churn rate: {df_clean['churned'].mean():.1%}")
