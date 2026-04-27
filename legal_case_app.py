import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder

# Load data
df = pd.read_csv('Legal_Case_Outcome.csv')

# Encode 'Crime Type'
le = LabelEncoder()
df['Crime Type'] = le.fit_transform(df['Crime Type'])

# Define features and target
X = df.drop(['Case ID', 'Outcome'], axis=1)
y = df['Outcome']

# Train model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LogisticRegression()
model.fit(X_train, y_train)

# ----------------------------
# 🔵 Streamlit UI starts here
# ----------------------------
st.title("⚖️ Legal Case Outcome Predictor")
st.write("Predict whether a defendant will be found **Guilty** or **Not Guilty** based on case details.")
st.caption("It has no connection with legal formalities or law.")

# Display available crime types
crime_types = list(le.classes_)
crime_type = st.selectbox("Select Crime Type", crime_types)

# User inputs
age = st.number_input("Enter Defendant Age", min_value=18, max_value=100, value=30)
convictions = st.number_input("Enter Number of Prior Convictions", min_value=0, max_value=10, value=0)
evidence_strength = st.slider("Evidence Strength (0.0 to 1.0)", min_value=0.0, max_value=1.0, step=0.01, value=0.5)
witness_count = st.number_input("Number of Witnesses", min_value=0, max_value=10, value=1)

# Predict button
if st.button("Predict Outcome"):
    try:
        encoded_crime = le.transform([crime_type])[0]
        input_data = pd.DataFrame([[encoded_crime, age, convictions, evidence_strength, witness_count]],
                                  columns=['Crime Type', 'Defendant Age', 'Prior Convictions', 'Evidence Strength', 'Witness Count'])
        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0][1]

        st.subheader("🧾 Prediction Result:")
        st.success("Verdict: Guilty" if prediction == 1 else "Verdict: Not Guilty")
        st.info(f"Probability of being Guilty: **{round(probability * 100, 2)}%**")
    except Exception as e:
        st.error(f"Error during prediction: {e}")
