# Customer Churn Prediction

Predicting which telecom customers are likely to leave, so a retention team can act before they go.

## Data
[IBM Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn): 7,043 customers, 20 features. About 26.5% of customers churned. To run this yourself, download the CSV from Kaggle and place it in a `data/` folder.

## Approach
1. **Cleaning:** fixed `TotalCharges` (stored as text, 11 blanks for brand-new customers), dropped the ID column
2. **Exploration:** churn by contract type, internet service, payment method, tenure
3. **Preprocessing:** stratified 80/20 train/test split, scaled numeric columns, one-hot encoded categories
4. **Models:** logistic regression, random forest, gradient boosting, compared with 5-fold cross-validation

## Results (test set)

| Model | AUC | Churn precision | Churn recall |
|---|---|---|---|
| Logistic Regression | 0.842 | 0.50 | 0.78 |
| Random Forest | 0.819 | 0.55 | 0.64 |
| Gradient Boosting | 0.843 | 0.67 | 0.52 |

![ROC curves](images/roc_curves.png)

## Key findings
- [Your finding 1 about contract type]
- [Your finding 2 about tenure]
- [Your finding 3 about internet service or payment method]

![Churn drivers](images/churn_drivers.png)

## Takeaways
- Logistic regression matched gradient boosting on AUC and is easier to explain
- Accuracy is misleading here, because predicting "stays" for everyone scores about 73%. Recall and precision on the churn class matter more.
- [One sentence on which threshold or model you'd choose and why]

## Run it
```
pip install -r requirements.txt
jupyter notebook churn.ipynb
```

## Tools
Python, pandas, scikit-learn, matplotlib, seaborn