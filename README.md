# E-Commerce Customer Segmentation & Churn Prediction

A data science project that analyzes e-commerce customer behavior using **RFM analysis, K-Means clustering, and machine learning-based churn prediction**.

The project uses the **Online Retail dataset** to identify different customer segments and predict customers who are at high risk of churning.

## Project Overview

This project answers two key business questions:

1. **Who are our most valuable customers?**
2. **Which customers are likely to stop purchasing?**

The workflow covers the complete data science pipeline:

```text
Raw Transaction Data
        ↓
Data Cleaning
        ↓
Exploratory Data Analysis
        ↓
RFM Analysis
        ↓
Customer Segmentation
        ↓
Feature Engineering
        ↓
Churn Prediction
        ↓
Model Evaluation
        ↓
High-Risk Customer Identification
```

## Technologies Used

* **Python**
* **Pandas** — data manipulation and analysis
* **NumPy** — numerical computations
* **Matplotlib** — data visualization
* **Seaborn** — statistical visualization
* **Scikit-learn** — machine learning
* **K-Means** — customer segmentation
* **Logistic Regression** — baseline churn model
* **Random Forest** — churn prediction

## Dataset

The project uses the **Online Retail dataset**, containing transaction-level data from an online retailer.

Main columns:

| Column        | Description                |
| ------------- | -------------------------- |
| `InvoiceNo`   | Transaction/invoice number |
| `StockCode`   | Product identifier         |
| `Description` | Product description        |
| `Quantity`    | Number of units purchased  |
| `InvoiceDate` | Transaction date and time  |
| `UnitPrice`   | Price per unit             |
| `CustomerID`  | Customer identifier        |
| `Country`     | Customer's country         |

Place the CSV file in the project directory:

```text
ecommerce-project/
├── Online Retail.csv
└── ecommerce_analysis.py
```

## Features

### 1. Data Cleaning

The dataset is cleaned by:

* Removing missing customer IDs
* Removing cancelled transactions
* Removing invalid quantities
* Removing invalid prices
* Removing duplicates
* Converting transaction dates
* Creating transaction-level revenue

```python
TotalAmount = Quantity × UnitPrice
```

### 2. Exploratory Data Analysis

The project analyzes:

* Monthly revenue
* Revenue distribution
* Top countries by revenue
* Customer purchasing behavior
* RFM distributions

Visualizations are created using **Matplotlib and Seaborn**.

### 3. RFM Analysis

Customers are analyzed using:

* **Recency** — how recently a customer purchased
* **Frequency** — how often a customer purchased
* **Monetary Value** — how much a customer spent

The RFM values are log-transformed and standardized before clustering.

### 4. Customer Segmentation

**K-Means clustering** is used to group customers based on their purchasing behavior.

The project evaluates different cluster counts using:

* Elbow Method
* Silhouette Score

The resulting clusters are interpreted as business segments such as:

* High Value Customers
* Loyal Customers
* Potential Customers
* At Risk Customers

### 5. Churn Prediction

Churn is defined using **future purchasing behavior** rather than directly using Recency.

Historical customer behavior is used to create features such as:

* Purchase frequency
* Monetary value
* Total quantity
* Number of unique products
* Number of invoices
* Average order value
* Customer lifetime duration

The models used are:

* Logistic Regression
* Random Forest Classifier

### 6. Model Evaluation

Models are compared using:

* Accuracy
* Precision
* Recall
* F1 Score
* ROC-AUC
* Confusion Matrix

The project also analyzes **feature importance** from the Random Forest model.

### 7. High-Risk Customers

The trained model generates a churn probability for each customer.

Customers can then be ranked by their predicted churn probability to identify those who may require retention efforts.

Example:

```text
Customer ID     Segment              Churn Probability
------------------------------------------------------
17850           At Risk Customers         0.87
13047           Potential Customers       0.81
15311           At Risk Customers         0.76
```

## Project Structure

```text
ecommerce-project/
│
├── Online Retail.csv
├── ecommerce_analysis.py
│
├── high_risk_customers.csv
├── customer_segments.csv
├── model_comparison.csv
│
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/yourusername/ecommerce-customer-analytics.git
cd ecommerce-customer-analytics
```

Install the dependencies:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

## Running the Project

Make sure `Online Retail.csv` is in the project directory and run:

```bash
python ecommerce_analysis.py
```

The script will:

1. Load and clean the dataset
2. Perform exploratory analysis
3. Calculate RFM metrics
4. Segment customers using K-Means
5. Create churn prediction features
6. Train Logistic Regression and Random Forest models
7. Compare model performance
8. Generate customer churn probabilities
9. Export analysis results to CSV files

## Output Files

### `customer_segments.csv`

Contains customer-level RFM metrics and assigned segments.

### `high_risk_customers.csv`

Contains customers ranked according to predicted churn probability.

### `model_comparison.csv`

Contains performance metrics for the machine learning models.

## Key Learning Outcomes

This project demonstrates practical experience with:

* Data cleaning and preprocessing
* Exploratory Data Analysis
* Feature engineering
* RFM customer analytics
* Unsupervised learning
* Supervised learning
* Classification
* Model evaluation
* Data visualization
* Business-oriented interpretation of ML results

## Future Improvements

Possible extensions include:

* Build an interactive **Streamlit dashboard**
* Add additional classification algorithms such as XGBoost
* Perform hyperparameter tuning with GridSearchCV
* Add SHAP-based model explainability
* Create automated customer retention recommendations
* Deploy the churn prediction model as an API

## Disclaimer

This project is intended for educational and portfolio purposes. Churn predictions are based on historical purchasing behavior and should be treated as probabilistic estimates rather than definitive customer outcomes.
