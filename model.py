import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix
import joblib
import os

class LoanApprovalModel:
    def __init__(self, csv_path='data/Loan.csv', model_path='saved_model.pkl'):
        self.csv_path = csv_path
        self.model_path = model_path
        self.le_dict = {}
        self.model = None

        # Load existing model if available, else train
        if os.path.exists(self.model_path):
            print("✅ Pre-trained model found. Loading from disk...")
            self.load_model()
        else:
            print("⚙️ No saved model found. Training a new one...")
            self.train_model()

    def preprocess(self, data):
        # Handle missing values
        data.ffill(inplace=True)

        # Select important columns
        features = [
            'Age', 'CreditScore', 'NumberOfDependents', 'DebtToIncomeRatio',
            'SavingsAccountBalance', 'CheckingAccountBalance', 'LoanPurpose',
            'AnnualIncome', 'LoanAmount', 'LoanDuration', 'EmploymentStatus',
            'EducationLevel', 'MaritalStatus'
        ]
        target = 'LoanApproved'

        df = data[features + [target]].copy()

        # Encode categorical columns
        categorical_cols = ['LoanPurpose', 'EmploymentStatus', 'EducationLevel', 'MaritalStatus']
        for col in categorical_cols:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col])
            self.le_dict[col] = le

        return df[features], df[target]

    def train_model(self):
        data = pd.read_csv(self.csv_path)
        X, y = self.preprocess(data)

        # Split into training and testing data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        # Train Random Forest model
        self.model = RandomForestClassifier(n_estimators=150, random_state=42)
        self.model.fit(X_train, y_train)

        # Evaluate
        preds = self.model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds)
        rec = recall_score(y_test, preds)
        cm = confusion_matrix(y_test, preds)

        print("📊 Model Evaluation Metrics:")
        print(f"   Accuracy : {acc:.4f}")
        print(f"   Precision: {prec:.4f}")
        print(f"   Recall   : {rec:.4f}")
        print("   Confusion Matrix:")
        print(cm)

        # Save model + encoders
        self.save_model()
        print("💾 Model saved successfully as", self.model_path)

    def save_model(self):
        joblib.dump({'model': self.model, 'encoders': self.le_dict}, self.model_path)

    def load_model(self):
        saved_data = joblib.load(self.model_path)
        self.model = saved_data['model']
        self.le_dict = saved_data['encoders']

    def encode_input(self, input_df):
        df = input_df.copy()
        for col, le in self.le_dict.items():
            df[col] = le.transform(df[col])
        return df

    def predict(self, input_df):
        input_encoded = self.encode_input(input_df)
        prediction = self.model.predict(input_encoded)[0]
        proba = self.model.predict_proba(input_encoded)[0]
        prob_val = proba[prediction]
        return prediction, prob_val
