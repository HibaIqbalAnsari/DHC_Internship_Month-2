# DHC_Internship_Month-2

TASK 2: End-to-End ML Pipeline with Scikit-learn Pipeline API

-> Objective: To build a reusable, production-ready machine learning pipeline for predicting customer churn using the Telco Customer Churn dataset.

-> Methodology / Approach:
1. Data Preparation: Loaded the dataset, cleaned TotalCharges, dropped customerID, and encoded the target variable Churn.
2. Preprocessing Pipeline: Created a ColumnTransformer with StandardScaler for numeric features and OneHotEncoder for categorical features, integrated into Pipeline objects.
3. Model Training & Tuning: Trained and hyperparameter-tuned Logistic Regression and Random Forest models using GridSearchCV with F1-scoring.
4. Evaluation & Export: Evaluated models on the test set using various metrics (F1-score, ROC-AUC, etc.), selected the best performing model (Logistic Regression in this case), and exported the full pipeline using joblib.

-> Key Results or Observations:
The dataset exhibited an imbalanced churn distribution.
Logistic Regression showed slightly better performance (F1-score: 0.604, ROC-AUC: 0.841) compared to Random Forest (F1-score: 0.578, ROC-AUC: 0.838) on the test set, leading to its selection as the final model.
The end-to-end pipeline, including preprocessing and the trained model, was successfully exported for future use.

TASK 5: Auto Tagging Support Tickets Using LLM

-> Objective: Automatically tag free-text support tickets using LLMs, comparing zero-shot and fine-tuned performance, and applying few-shot learning to output the top-3 most probable tags per ticket.

-> Methodology / Approach:
1. Loaded a sample support ticket dataset.
2. Defined candidate tag categories.
3. Implemented zero-shot tagging using facebook/bart-large-mnli.
4. Implemented few-shot tagging with prompt engineering using google/flan-t5-base.
5. Established a fine-tuned baseline using TF-IDF + Logistic Regression trained on labeled tickets.
6. Compared the performance of zero-shot vs. fine-tuned approaches.
7. Outputted the top 3 most probable tags for each method.

-> Key Results or Observations:
1. The fine-tuned baseline significantly outperformed the zero-shot LLM, achieving an accuracy of approximately 90.48% compared to the zero-shot's 19.05% on the sampled test data.
2. Zero-shot requires no labeled data and generalizes well, but its accuracy depends on the semantic distinctiveness of tags.
3. The fine-tuned baseline needs labeled data but yields higher accuracy by learning from specific ticket distributions.
4. Few-shot prompting (not directly evaluated for accuracy in the final comparison, but mentioned as improving LLM performance) sits between these, requiring no training but using examples to enhance results.
