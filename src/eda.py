"""
Exploratory Data Analysis Module
IBM Data Analyst Project
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')


class ExploratoryAnalysis:
    """
    Comprehensive EDA toolkit for customer churn analysis.
    Provides summary statistics, visualizations, and pattern detection.
    """
    
    def __init__(self, figsize: Tuple[int, int] = (12, 8)):
        self.figsize = figsize
        plt.style.use('seaborn-v0_8-whitegrid')
        sns.set_palette("husl")
    
    def data_overview(self, df: pd.DataFrame) -> dict:
        """Generate comprehensive data overview"""
        overview = {
            'shape': df.shape,
            'columns': df.columns.tolist(),
            'dtypes': df.dtypes.value_counts().to_dict(),
            'missing': df.isnull().sum().to_dict(),
            'missing_pct': (df.isnull().sum() / len(df) * 100).round(2).to_dict(),
            'duplicates': df.duplicated().sum(),
            'memory_usage': f"{df.memory_usage(deep=True).sum() / 1024**2:.2f} MB"
        }
        
        print("="*60)
        print("DATA OVERVIEW")
        print("="*60)
        print(f"Rows: {overview['shape'][0]:,}")
        print(f"Columns: {overview['shape'][1]}")
        print(f"Duplicates: {overview['duplicates']}")
        print(f"Memory: {overview['memory_usage']}")
        print("\nColumn Types:")
        for dtype, count in overview['dtypes'].items():
            print(f"  {dtype}: {count}")
        
        return overview
    
    def numeric_summary(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generate summary statistics for numeric columns"""
        numeric_df = df.select_dtypes(include=[np.number])
        
        summary = numeric_df.describe().T
        summary['missing'] = numeric_df.isnull().sum()
        summary['skew'] = numeric_df.skew()
        summary['kurtosis'] = numeric_df.kurtosis()
        
        print("\n" + "="*60)
        print("NUMERIC SUMMARY")
        print("="*60)
        print(summary.round(2).to_string())
        
        return summary
    
    def categorical_summary(self, df: pd.DataFrame) -> dict:
        """Generate summary for categorical columns"""
        cat_cols = df.select_dtypes(include=['object', 'category']).columns
        
        summary = {}
        print("\n" + "="*60)
        print("CATEGORICAL SUMMARY")
        print("="*60)
        
        for col in cat_cols:
            value_counts = df[col].value_counts()
            summary[col] = {
                'unique': df[col].nunique(),
                'top': value_counts.index[0],
                'top_freq': value_counts.iloc[0],
                'distribution': value_counts.to_dict()
            }
            print(f"\n{col}:")
            print(f"  Unique values: {summary[col]['unique']}")
            print(f"  Top value: {summary[col]['top']} ({summary[col]['top_freq']})")
        
        return summary
    
    def churn_analysis(self, df: pd.DataFrame, target_col: str = 'churned') -> dict:
        """Analyze churn rates across different segments"""
        if target_col not in df.columns:
            raise ValueError(f"Target column '{target_col}' not found")
        
        results = {
            'overall_rate': df[target_col].mean(),
            'by_segment': {}
        }
        
        print("\n" + "="*60)
        print("CHURN ANALYSIS")
        print("="*60)
        print(f"Overall Churn Rate: {results['overall_rate']:.1%}")
        
        # Analyze by categorical variables
        cat_cols = df.select_dtypes(include=['object', 'category']).columns
        
        for col in cat_cols:
            rates = df.groupby(col)[target_col].agg(['mean', 'count'])
            rates.columns = ['churn_rate', 'count']
            results['by_segment'][col] = rates.to_dict()
            
            print(f"\n{col}:")
            for idx, row in rates.iterrows():
                print(f"  {idx}: {row['churn_rate']:.1%} (n={int(row['count'])})")
        
        return results
    
    def plot_distributions(self, df: pd.DataFrame, 
                           columns: List[str] = None,
                           save_path: str = None):
        """Plot distributions of numeric columns"""
        if columns is None:
            columns = df.select_dtypes(include=[np.number]).columns.tolist()
        
        n_cols = 3
        n_rows = (len(columns) + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4*n_rows))
        axes = axes.flatten() if n_rows > 1 else [axes] if n_cols == 1 else axes
        
        for i, col in enumerate(columns):
            ax = axes[i]
            df[col].hist(bins=30, ax=ax, edgecolor='black', alpha=0.7)
            ax.set_title(f'Distribution of {col}', fontsize=12)
            ax.set_xlabel(col)
            ax.set_ylabel('Frequency')
        
        # Hide empty subplots
        for j in range(i + 1, len(axes)):
            axes[j].set_visible(False)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_correlation_matrix(self, df: pd.DataFrame, save_path: str = None):
        """Plot correlation heatmap for numeric columns"""
        numeric_df = df.select_dtypes(include=[np.number])
        corr_matrix = numeric_df.corr()
        
        plt.figure(figsize=(12, 10))
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        
        sns.heatmap(
            corr_matrix,
            mask=mask,
            annot=True,
            fmt='.2f',
            cmap='RdBu_r',
            center=0,
            square=True,
            linewidths=0.5,
            cbar_kws={'shrink': 0.8}
        )
        
        plt.title('Correlation Matrix', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        return corr_matrix
    
    def plot_churn_comparison(self, df: pd.DataFrame, 
                               feature: str,
                               target: str = 'churned',
                               save_path: str = None):
        """Plot churn rate comparison by feature"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Plot 1: Count by category
        ax1 = axes[0]
        df.groupby([feature, target]).size().unstack().plot(
            kind='bar', stacked=True, ax=ax1, 
            color=['#2ecc71', '#e74c3c']
        )
        ax1.set_title(f'Customer Count by {feature}', fontsize=12)
        ax1.set_xlabel(feature)
        ax1.set_ylabel('Count')
        ax1.legend(['Retained', 'Churned'])
        ax1.tick_params(axis='x', rotation=45)
        
        # Plot 2: Churn rate by category
        ax2 = axes[1]
        churn_rates = df.groupby(feature)[target].mean().sort_values(ascending=False)
        colors = plt.cm.RdYlGn_r(churn_rates / churn_rates.max())
        churn_rates.plot(kind='bar', ax=ax2, color=colors)
        ax2.set_title(f'Churn Rate by {feature}', fontsize=12)
        ax2.set_xlabel(feature)
        ax2.set_ylabel('Churn Rate')
        ax2.axhline(y=df[target].mean(), color='red', linestyle='--', label='Average')
        ax2.legend()
        ax2.tick_params(axis='x', rotation=45)
        
        # Add percentage labels
        for i, v in enumerate(churn_rates):
            ax2.text(i, v + 0.01, f'{v:.1%}', ha='center', fontsize=9)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_tenure_analysis(self, df: pd.DataFrame,
                             tenure_col: str = 'tenure_months',
                             target: str = 'churned',
                             save_path: str = None):
        """Analyze churn by customer tenure"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Plot 1: Tenure distribution by churn status
        ax1 = axes[0]
        for status in [0, 1]:
            label = 'Churned' if status else 'Retained'
            df[df[target] == status][tenure_col].hist(
                bins=20, alpha=0.6, ax=ax1, label=label
            )
        ax1.set_title('Tenure Distribution by Churn Status', fontsize=12)
        ax1.set_xlabel('Tenure (months)')
        ax1.set_ylabel('Frequency')
        ax1.legend()
        
        # Plot 2: Churn rate by tenure group
        ax2 = axes[1]
        tenure_bins = pd.cut(df[tenure_col], bins=[0, 6, 12, 24, 48, 72])
        churn_by_tenure = df.groupby(tenure_bins)[target].mean()
        churn_by_tenure.plot(kind='bar', ax=ax2, color='coral', edgecolor='black')
        ax2.set_title('Churn Rate by Tenure Group', fontsize=12)
        ax2.set_xlabel('Tenure Group (months)')
        ax2.set_ylabel('Churn Rate')
        ax2.tick_params(axis='x', rotation=45)
        
        for i, v in enumerate(churn_by_tenure):
            ax2.text(i, v + 0.01, f'{v:.1%}', ha='center', fontsize=9)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()


if __name__ == "__main__":
    # Load data
    df = pd.read_csv('data/processed/cleaned_data.csv')
    
    # Initialize EDA
    eda = ExploratoryAnalysis()
    
    # Run analysis
    overview = eda.data_overview(df)
    numeric_summary = eda.numeric_summary(df)
    cat_summary = eda.categorical_summary(df)
    churn_results = eda.churn_analysis(df)
    
    # Generate visualizations
    eda.plot_distributions(df, save_path='reports/figures/distributions.png')
    eda.plot_correlation_matrix(df, save_path='reports/figures/correlation.png')
    eda.plot_churn_comparison(df, 'contract_type', save_path='reports/figures/churn_by_contract.png')
    eda.plot_tenure_analysis(df, save_path='reports/figures/tenure_analysis.png')
