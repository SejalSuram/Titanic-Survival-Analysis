import pandas as pd
import matplotlib.pyplot as plt
#read dataset
df = pd.read_csv("titanic_datasets.csv")

#head->print first 5 rows of dataset
print(df.head())

#count total passengers
print("Total Passengers:", len(df))

#survivors column contians 1->survived,0->died Adding them gives total survivors
survivors = df["Survived"].sum()
print("Total Survivors:",survivors)

#calculate survival rate %
survival_rate = (survivors / len(df)) * 100
print("Survival Rate:", round(survival_rate, 2), "%")

#Analyze Men vs Women who survived major
gender_survival = df.groupby("Sex")["Survived"].mean()*100
print("\nSurvival Rate by Gender:")
print(gender_survival)

#Analyze Passenger Class:To know which class passengers survived more
class_survival = df.groupby("Pclass")["Survived"].mean() * 100
print("\nSurvival Rate by Class:")
print(class_survival)

#Average age
average_age = df["Age"].mean()
print("\nAverage Age:", round(average_age, 2))

#Data Visualization
class_survival.plot(kind="bar")
plt.title("Survival Rate by Passenger Class")
plt.xlabel("Passenger Class")
plt.ylabel("Survival Percentage")
plt.show()

#Age distribution histogram
plt.figure(figsize=(8,5))
plt.hist(df["Age"].dropna(), bins=10)
plt.title("Age Distribution of Titanic Passengers")
plt.xlabel("Age")
plt.ylabel("Number of Passengers")
plt.grid(True)
plt.show()
