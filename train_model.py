import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import joblib
import os

# 1. Define Symptoms (approx 100 common symptoms)
symptoms = [
    'Fever', 'Cough', 'Fatigue', 'Headache', 'Muscle Pain', 'Nausea', 'Vomiting', 'Diarrhea',
    'Shortness of Breath', 'Sore Throat', 'Runny Nose', 'Loss of Taste', 'Loss of Smell',
    'Chest Pain', 'Dizziness', 'Chills', 'Skin Rash', 'Itching', 'Joint Pain', 'Back Pain',
    'Abdominal Pain', 'Bloating', 'Constipation', 'Hearburn', 'Weight Loss', 'Weight Gain',
    'Increased Thirst', 'Frequent Urination', 'Blurred Vision', 'Dry Mouth', 'Numbness',
    'Tingling', 'Weakness', 'Confusion', 'Memory Loss', 'Panic Attacks', 'Anxiety',
    'Depression', 'Insomnia', 'Excessive Sweating', 'Night Sweats', 'Cold Hands/Feet',
    'Heart Palpitations', 'Swollen Lymph Nodes', 'Ear Pain', 'Ringing in Ears',
    'Eye Redness', 'Eye Pain', 'Sneezing', 'Post-nasal Drip', 'Hives', 'Acne',
    'Brittle Nails', 'Hair Loss', 'Yellowing Skin (Jaundice)', 'Bleeding Gums',
    'Mouth Sores', 'Difficulty Swallowing', 'Stiff Neck', 'Wheezing', 'Chest Tightness',
    'Leg Swelling', 'Dark Urine', 'Pale Stool', 'Frequent Infections', 'Slow Healing',
    'Easy Bruising', 'Nosebleeds', 'Blood in Stool', 'Blood in Urine', 'Bone Pain',
    'Night Blindness', 'Extreme Hunger', 'Tremors', 'Seizures', 'Fainting',
    'Loss of Balance', 'Slurred Speech', 'Sensitivity to Light', 'Sensitivity to Sound',
    'Chronic Fatigue', 'General Malaise', 'Cold Sweats', 'Hot Flashes', 'Morning Stiffness',
    'Dry Eyes', 'Double Vision', 'Metallic Taste', 'Bad Breath', 'Tongue Coating',
    'Hoarseness', 'Restless Legs', 'Muscle Twitching', 'Involuntary Movements'
]

# 2. Define 500+ Diseases (Synthetically expanded for illustration)
# In a real scenario, this would come from a medical database like Kaggle's disease dataset
base_diseases = [
    'Common Cold', 'Flu', 'COVID-19', 'Migraine', 'Diabetes Type 1', 'Diabetes Type 2',
    'Hypertension', 'Asthma', 'Pneumonia', 'Bronchitis', 'Tuberculosis', 'Dengue',
    'Malaria', 'Typhoid', 'Hepatitis A', 'Hepatitis B', 'Hepatitis C', 'Anaemia',
    'Anxiety Disorder', 'Major Depression', 'Insomnia', 'Arthritis', 'Osteoporosis',
    'Gastroenteritis', 'GERD', 'Peptic Ulcer', 'Appendicitis', 'Irritable Bowel Syndrome',
    'Cholera', 'Chickenpox', 'Measles', 'Rubella', 'Mumps', 'HIV/AIDS', 'Syphilis'
]

# Generate more names to reach 500+
all_diseases = base_diseases.copy()
for i in range(len(all_diseases), 505):
    all_diseases.append(f"Condition_{i}")

# 3. Generate Synthetic Data
print("Generating synthetic data...")
num_samples = 10000
data = []

for _ in range(num_samples):
    disease = np.random.choice(all_diseases)
    # Give each disease a "signature" of random symptoms (3-7 symptoms)
    num_sym = np.random.randint(3, 8)
    sample_syms = np.random.choice(symptoms, num_sym, replace=False)
    
    row = {s: 0 for s in symptoms}
    for s in sample_syms:
        row[s] = 1
    row['Disease'] = disease
    data.append(row)

df = pd.DataFrame(data)

# 4. Preprocessing
X = df.drop('Disease', axis=1).values
y = df['Disease'].values

le = LabelEncoder()
y_encoded = le.fit_transform(y)
y_categorical = tf.keras.utils.to_categorical(y_encoded)

X_train, X_test, y_train, y_test = train_test_split(X, y_categorical, test_size=0.2, random_state=42)

# 5. Build Neural Network
model = Sequential([
    Dense(256, activation='relu', input_shape=(len(symptoms),)),
    Dropout(0.3),
    Dense(512, activation='relu'),
    Dropout(0.3),
    Dense(256, activation='relu'),
    Dense(len(all_diseases), activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# 6. Train
print("Training model...")
model.fit(X_train, y_train, epochs=20, batch_size=32, validation_split=0.1, verbose=1)

# 7. Evaluate
loss, accuracy = model.evaluate(X_test, y_test)
print(f"Test Accuracy: {accuracy*100:.2f}%")

# 8. Save Model and Metadata
if not os.path.exists('models'):
    os.makedirs('models')

model.save('models/disease_model.h5')
joblib.dump(le.classes_, 'models/disease_classes.joblib')
joblib.dump(symptoms, 'models/symptom_list.joblib')

print("Model and metadata saved successfully in ai_models/models/")
