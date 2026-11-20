# JobEka ML Models

AI-powered job matching models developed for the JobEka mobile application.

---

## 👥 Group Members

- K.M.L. Sampath ([@lahirukm](https://github.com/lahirukm))
- Sanjula Ashan Ananda
- M.N.S.K. Bandara

---

## 📌 Project Overview

JobEka is a smart job matching platform that uses machine learning to recommend suitable jobs and candidates.

Two separate models were developed to handle different job types efficiently.

---

## 🔵 Part-Time Model (Location-Based)

This model is designed for quick job matching based on location and availability.

### Features:

- distance_km
- availability_match
- skill_match_ratio
- trust_score
- reliability_score

### Output:

- 0 = Poor Match
- 1 = Medium Match
- 2 = Strong Match

---

## 🟢 Full-Time Model (Skill-Based)

This model is designed for career-based job matching using professional criteria.

### Features:

- skill_match
- experience_match
- salary_match
- education_match
- language_match
- trust_score
- reliability_score
- completed_jobs_count
- cancelled_jobs_count
- no_show_count

### Output:

- 0 = Poor Match
- 1 = Medium Match
- 2 = Strong Match

---

## 🧠 Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Random Forest Classifier
- Joblib

---

## 📊 Results

- Part-Time Model Accuracy ≈ 91% (RandomForest, 200 trees, tuned with grid search)
- Full-Time Model Accuracy ≈ 80%
- Realistic classification performance
- Balanced predictions across classes

---

## 🚀 Project Status

✔ Machine learning models completed  
✔ Integrated into the production **FastAPI** backend ([jobeka-backend](https://github.com/lahirukm/jobeka-backend))  
✔ Serving real-time predictions to the JobEka Android app ([Job_Eka](https://github.com/lahirukm/Job_Eka))  
✔ Deployed on Render

---

## 🎯 Final Note

This project demonstrates how machine learning and mobile applications can be combined to solve real-world job matching problems efficiently.
