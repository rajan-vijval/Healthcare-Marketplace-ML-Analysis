# Healthcare-Marketplace-ML-Analysis

## Problem
- The dataset contains time information on when healthcare providers posted jobs, when workers signed up for shifts, worker pay rate, and provider charge rate
- This analysis seeks to maximize the number of workers signing up and working shifts
- A classifier model is built to maximize the ‘IS_VERIFIED’ column, which represents a worker showing up and working a shift

## Methodology
- A RandomForestClassifier, LightGBMClassifier, and XGBoostClassifier are built with ‘IS_VERIFIED’ as the target
- The decision modelled is whether or not a worker accepts and works a shift
- This decision point occurs when the worker decides to sign up and work a shift, after the ‘OFFER_VIEWED_AT’ timestamp but before ‘CLAIMED_AT’ or ‘CANCELED_AT’

## Exploratory Data Analysis (EDA)
- Figure 1 shows a significant class imbalance with our ‘IS_VERIFIED’ target - 5725 (4.72%) positive samples and 115504 (95.28%) negative samples
- This imbalance is accounted for by undersampling the negative class in a preprocessing step

## Preprocessing
- The total dataset contained 121,230 rows.
- Many rows had a single missing value; 3 rows (CLAIMED_AT, DELETED_AT, and CANCELED_AT) had missing values by design
- The missing value was first dropped from the target ‘IS_VERIFIED’ (because missing values are always dropped not imputed for targets)
Three binary features were one-hot encoded (‘IS_VERIFIED’, ‘IS_NCNS’, ‘SLOT’) for the XGBoost, LightGBM, and RandomForest models.
- The ID columns were dropped
- The Charge_Rate column was dropped because it was not visible to the worker and not part of that decision process
- 5725 (4.72%) rows had positive labels, 115504 (95.28%) rows had negative labels
- Twice the number of positive classes (11450) were sampled from the negative classes to reduce the class imbalance but also maintain a higher row size
- A 20% holdout set was extracted prior to the analysis

## Feature Engineering
- Month, Day, Hour, and Year columns were extracted from ‘SHIFT_CREATED_AT’ column only to avoid target leakage by extracting information from other timestamp data
- ‘SecondsFromJanuary’ and ‘SecondsFromDecember’ were engineered to capture time of year
- Ratio and differences features were calculated from the two numerical features, duration and pay rate, as duration/pay rate and duration - pay rate
- A feature named NoticeTime was calculated as the difference between ‘SHIFT_START_TIME‘SHIFT_CREATED_AT’ to capture the time employees had to respond to the offer
- NoticeTime represented the healthcare provider’s side of the decision process
- A feature named EmployeeResponseTime was calculated as ‘OFFER_VIEWED_AT’ -
‘SHIFT_CREATED_AT’ to capture the worker response time to shift postings
- EmployeeResponseTime represented the worker’s side of the decision process
- Final feature selection: [DURATION, SLOT, IS_NCNS, PAY_RATE, MonthOfYear, Hour, Year, SecondsSinceJanuary, SecondsSinceDecember, DurationPayRation, DurationPayDifference, NoticeTime, EmployeeResponseTime]

## Model Building
- A 20% holdout was randomly sampled prior to the train/test split for use in model evaluation
- An 80/20 train/test split on the remaining rows was used to split the training and test sets
- A RandomForestClassifier, LightGBMClassifier, and XGBoostClassifier were built
- The baseline RandomForestClassifier with .95 accuracy outputted feature importance, used to extract the top 10 features, as shown in Figure 2
- Each model was built and evaluated with accuracy and ROC AUC at baseline, with the top 10 features, and hyperparameter tuned
- RandomizedSearchCV was used to hyperparameter tune the models
- A model blender was built using the baseline and tuned models which combined the probability outputs of all the models using a LogisticRegression
- The top 10 features were not used for the blended model because this feature reduction did not improve accuracy

## Evaluation
- Accuracy was used as a rough estimate of model performance
- ROC AUC was used to measure the discriminative ability of the model between the
positive and negative classes

## Conclusion
- Choosing only the top 10 features did not significantly improve the accuracy of any model, and actually significantly decreased the accuracy of the XGBoost model
- We choose the Blended Tuned Model as the best model because it has the highest ROC AUC score and the highest accuracy
- We conclude that EmployeeResponseTime and NoticeTime are two significant predictors of a worker signing up and showing up to work