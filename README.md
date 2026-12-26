# decision_classification_tree

import pandas as pd

from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# 1. Create sample dataset
data = {
    "complaints": [0, 1, 0, 2, 3, 4, 5, 3, 1, 4, 2, 5],
    "monthly_bill": [500, 600, 550, 700, 1500, 1800,
                     2000, 1600, 650, 1900, 750, 2100],
    "contract_months": [24, 24, 12, 24, 1, 1,
                        1, 1, 24, 1, 12, 1],
    "churn": [0, 0, 0, 0, 1, 1, 1, 1, 0, 1, 0, 1]
}

df = pd.DataFrame(data)

# 2. Separate features and target
X = df[["complaints", "monthly_bill", "contract_months"]]
y = df["churn"]

# 3. Divide data into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

# 4. Create Decision Tree model
model = DecisionTreeClassifier(
    criterion="gini",
    max_depth=3,
    random_state=42
)

# 5. Train the model
model.fit(X_train, y_train)

# 6. Predict
y_pred = model.predict(X_test)

# 7. Evaluate
print("Predictions:", y_pred)
print("Actual:", y_test.values)

print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred, zero_division=0))

# 8. Predict for a new customer
new_customer = pd.DataFrame({
    "complaints": [4],
    "monthly_bill": [1700],
    "contract_months": [1]
})

prediction = model.predict(new_customer)

print("Churn prediction:", prediction[0])
