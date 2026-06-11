import streamlit as st
import pandas as pd
import joblib

# --- 1. LOAD YOUR 3 SAVED FILES ---
# Make sure these files are in the same folder as this app.py file
try:
    model = joblib.load('best_logistic_model.joblib')
    scaler = joblib.load('data_scaler.joblib')
    model_columns = joblib.load('training_columns.joblib')
except FileNotFoundError:
    st.error(
        "Error: Model or scaler files not found. Please make sure 'best_logistic_model.joblib', 'data_scaler.joblib', and 'training_columns.joblib' are in the same folder as app.py.")
    st.stop()
except Exception as e:
    st.error(f"An error occurred while loading files: {e}")
    st.stop()

# --- 2. CREATE THE UI (THE INPUT FORM) ---
st.set_page_config(page_title="Student Depression Prediction", layout="centered")
st.title('🎓 Student Depression Risk Predictor')
st.write("This app predicts the risk of depression based on student inputs. Please fill out all fields.")

# --- Create columns for a cleaner layout ---
col1, col2 = st.columns(2)

with col1:
    st.header("Personal Info")
    age = st.number_input('Your Age', min_value=15, max_value=50, value=20)
    gender = st.selectbox('Gender', ['Male', 'Female'])
    city = st.selectbox('City', ['Bangalore', 'Visakhapatnam', 'Srinagar', 'Varanasi', 'Jaipur',
                                 'Mumbai', 'Chennai', 'Pune', 'Delhi', 'Hyderabad',
                                 'Ahmedabad', 'Kolkata', 'Nagpur', 'Surat', 'Lucknow', 'Kanpur',
                                 'Indore', 'Thane', 'Bhopal', 'Patna', 'Vadodara', 'Ghaziabad',
                                 'Ludhiana', 'Agra', 'Nashik', 'Faridabad', 'Meerut', 'Rajkot',
                                 'Kalyan', 'Vasai-Virar'])  # Add all cities from your dataset

    profession = st.selectbox('Profession', ['Student', 'Pharmacist', 'Content Writer', 'Doctor', 'Teacher',
                                             'Entrepreneur', 'Lawyer', 'Manager', 'Chef',
                                             'Civil Engineer', 'Educational Consultant',
                                             'UX/UI Designer', 'Digital Marketer'])  # Add all professions

    degree = st.selectbox('Degree', ['B.Pharm', 'BSc', 'BA', 'BCA', 'M.Tech', 'B.Tech', 'B.Com',
                                     'MBA', 'BBA', 'BHM', 'MBBS', 'M.Com', 'MA', 'MSc', 'BE',
                                     'M.Pharm', 'Class 12', 'Others', 'MD', 'ME', 'M.Ed', 'PhD',
                                     'LLB', 'MCA', 'MHM', 'LLM', 'B.Ed'])  # Add all degrees

with col2:
    st.header("Academic & Lifestyle")
    cgpa = st.number_input('Current CGPA (or equivalent)', min_value=0.0, max_value=4.0, value=3.0, step=0.1)
    sleep_duration = st.slider('Average Sleep Duration (Hours)', 0.0, 12.0, value=7.0, step=0.5)
    work_study_hours = st.slider('Average Work/Study Hours (per day)', 0.0, 16.0, value=8.0, step=0.5)
    dietary_habits = st.selectbox('Dietary Habits', ['Healthy', 'Moderate', 'Unhealthy', 'Others'])

st.header("Health & Stress Survey")
# Use sliders for the 1-5 scale questions
academic_pressure = st.slider('Academic Pressure (1=Low, 5=High)', 1, 5, value=3)
work_pressure = st.slider('Work Pressure (1=Low, 5=High)', 1, 5, value=3)
study_satisfaction = st.slider('Study Satisfaction (1=Low, 5=High)', 1, 5, value=3)
job_satisfaction = st.slider('Job Satisfaction (1=Low, 5=High)', 1, 5, value=3)
financial_stress = st.slider('Financial Stress (1=Low, 5=High)', 1, 5, value=3)

# Binary (Yes/No) questions
suicidal_thoughts = st.radio('Have you ever had suicidal thoughts?', ['No', 'Yes'])
family_history = st.radio('Family History of Mental Illness?', ['No', 'Yes'])

# --- 3. CREATE THE PREDICT BUTTON ---
if st.button('Click to Predict', use_container_width=True):

    # --- 4. PREPROCESS THE USER'S INPUT ---
    # a. Create a dictionary from the inputs
    # This must match the *original* column names
    input_data = {
        'Age': age,
        'City': city,
        'Profession': profession,
        'Academic Pressure': academic_pressure,
        'Work Pressure': work_pressure,
        'CGPA': cgpa,
        'Study Satisfaction': study_satisfaction,
        'Job Satisfaction': job_satisfaction,
        'Sleep Duration': sleep_duration,
        'Dietary Habits': dietary_habits,
        'Degree': degree,
        'Have you ever had suicidal thoughts ?': suicidal_thoughts,
        'Work/Study Hours': work_study_hours,
        'Financial Stress': financial_stress,
        'Family History of Mental Illness': family_history,
        'Gender_Male': (gender == 'Male')  # Convert 'Male'/'Female' to True/False
    }

    # b. Convert the dictionary to a 1-row DataFrame
    input_df = pd.DataFrame([input_data])

    # c. One-hot encode the categorical data
    # This will create new columns like 'City_Bangalore', 'Degree_BA', etc.
    input_df_processed = pd.get_dummies(input_df)

    # d. **THE MOST IMPORTANT STEP**
    # Align the user's 1-row DataFrame with the 106 columns our model was trained on
    # It adds all the columns from 'model_columns' and fills them with 0
    # This ensures the model receives the *exact* 106-column format it expects
    input_df_aligned = input_df_processed.reindex(columns=model_columns, fill_value=0)

    # e. Scale the aligned data using our saved scaler
    input_scaled = scaler.transform(input_df_aligned)

    # --- 5. MAKE THE PREDICTION ---
    prediction = model.predict(input_scaled)
    prediction_proba = model.predict_proba(input_scaled)  # Get probability scores

    # --- 6. SHOW THE OUTPUT ---
    st.subheader('Prediction Result')

    # Get the confidence score
    probability_of_depression = prediction_proba[0][1] * 100  # Probability of '1' (Depression)
    probability_of_no_depression = prediction_proba[0][0] * 100  # Probability of '0' (No Depression)

    if prediction[0] == 1:
        st.error(f'**High Risk of Depression** (Confidence: {probability_of_depression:.2f}%)')
        st.warning('Please consider speaking with a mental health professional. Help is available.')
    else:
        st.success(f'**Low Risk of Depression** (Confidence: {probability_of_no_depression:.2f}%)')
        st.info('Remember to continue prioritizing your mental well-being.')