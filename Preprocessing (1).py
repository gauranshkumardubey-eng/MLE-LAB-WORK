import pandas as pd

df = pd.read_csv("F:\ML\Hospital_Readmisison_Dataset\hospital_readmissions_30k.csv")

df["diabetes"] = df["diabetes"].map({"Yes":1, "No":0})
df["hypertension"] = df["hypertension"].map({"Yes":1, "No":0})
df["readmitted_30_days"] = df["readmitted_30_days"].map({"Yes":1, "No":0})
df[["systolic_bp", "diastolic_bp"]] = df["blood_pressure"].str.split("/", expand=True).astype(float)
df = df.drop(columns=["blood_pressure"])
df = df.drop(columns=["discharge_destination","gender"])
df.dropna()

df = df[["patient_id","age","cholesterol","bmi","diabetes","hypertension","medication_count","length_of_stay","systolic_bp","diastolic_bp","readmitted_30_days"]]
df.to_csv("Preprocessed_data.csv", index=False)
