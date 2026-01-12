# 📉 Customer Churn Analysis & Prediction

> **IBM Data Analyst Professional Certificate Project**

A comprehensive data analysis project following the complete data analysis lifecycle: data cleaning, exploratory data analysis, statistical analysis, and actionable insights for reducing customer churn.

## 🎯 Features

- **Data Cleaning Pipeline**: Handle missing values, outliers, duplicates
- **Exploratory Data Analysis**: Visualize patterns and distributions
- **Statistical Analysis**: Hypothesis testing, correlation analysis
- **Cohort Analysis**: Customer behavior over time
- **Predictive Insights**: Churn risk indicators
- **Executive Report**: Actionable recommendations

## 🛠️ Tech Stack

- **Python 3.10+**
- **Pandas** - Data manipulation
- **NumPy** - Numerical operations
- **Matplotlib/Seaborn** - Visualization
- **SciPy** - Statistical tests
- **Jupyter Notebooks** - Analysis workflow

## 📁 Project Structure

```
customer-churn-analysis/
├── notebooks/
│   ├── 01_data_cleaning.ipynb
│   ├── 02_exploratory_analysis.ipynb
│   ├── 03_statistical_analysis.ipynb
│   ├── 04_cohort_analysis.ipynb
│   └── 05_insights_report.ipynb
├── src/
│   ├── data_cleaning.py
│   ├── eda.py
│   ├── statistics.py
│   └── visualization.py
├── data/
│   ├── raw/
│   │   └── customer_data.csv
│   └── processed/
│       └── cleaned_data.csv
├── reports/
│   ├── figures/
│   └── executive_summary.md
├── requirements.txt
└── README.md
```

## 📊 Analysis Workflow

```
┌─────────────────────────────────────────────────────────────┐
│                1. DATA COLLECTION                            │
│   Import customer data, contracts, usage, support tickets   │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                2. DATA CLEANING                              │
│   Handle nulls, outliers, duplicates, type conversions      │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│           3. EXPLORATORY DATA ANALYSIS                       │
│   Distributions, correlations, patterns, visualizations     │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│            4. STATISTICAL ANALYSIS                           │
│   Hypothesis tests, significance, confidence intervals      │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│              5. COHORT ANALYSIS                              │
│   Customer lifecycle, retention curves, behavior segments   │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│           6. INSIGHTS & RECOMMENDATIONS                      │
│   Key findings, churn drivers, action plan                  │
└─────────────────────────────────────────────────────────────┘
```

## 📈 Key Findings (Sample)

| Metric | Current | Target | Status |
|--------|---------|--------|--------|
| Monthly Churn Rate | 5.2% | < 3% | ⚠️ |
| Customer Lifetime Value | $2,340 | $3,000 | 🔄 |
| NPS Score | 42 | 50+ | 🔄 |
| Support Ticket Avg | 2.3/mo | < 1.5 | ⚠️ |

## 🔍 Churn Indicators Identified

1. **High Support Tickets**: Customers with 3+ tickets/month have 4x churn rate
2. **Payment Issues**: Late payments correlate with 60% higher churn
3. **Low Engagement**: Users with < 2 logins/week churn 3x more
4. **Contract Type**: Month-to-month contracts have 5x churn vs annual
5. **Tenure**: First 3 months are critical - 40% of churn happens here

## 🚀 Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run data cleaning
python src/data_cleaning.py

# Launch Jupyter for analysis
jupyter notebook notebooks/
```

## 💡 Key Concepts Demonstrated

1. **Data Wrangling**: Cleaning messy real-world data
2. **EDA Best Practices**: Systematic data exploration
3. **Statistical Rigor**: Proper hypothesis testing
4. **Cohort Analysis**: Time-based customer analysis
5. **Data Storytelling**: Communicating findings effectively
6. **Actionable Insights**: Translating analysis to business value

## 📝 License

MIT License - Abdallah Seyam
