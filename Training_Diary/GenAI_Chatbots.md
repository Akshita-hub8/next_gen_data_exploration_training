# Generative AI – Data Analytics and Chatbots

## Topics Covered

- Teen Mental Health Analytics Chatbot
- Dataset questions using Pandas
- SQL queries using DuckDB
- Prediction chatbot using Random Forest
- OpenAI API-based data analyst chatbot

## Practice Tasks and Code

```python
from google.colab import drive
drive.mount('/content/drive')
```

```python
import pandas as pd

df = pd.read_csv("/content/drive/MyDrive/Teen_Mental_Health_Dataset.csv")
```

```python
print("Teen Mental Health Chatbot")
print("Type 'exit' to quit.\n")

while True:

    question = input("Ask a question: ").lower()

    if question == "exit":
        break

    elif "average age" in question:
        print("Average Age:", round(df["age"].mean(),2))

    elif "average sleep" in question:
        print("Average Sleep Hours:", round(df["sleep_hours"].mean(),2))

    elif "average stress" in question:
        print("Average Stress:", round(df["stress_level"].mean(),2))

    elif "highest stress" in question:
        print(df.nlargest(5,"stress_level")[["age","gender","stress_level"]])

    elif "depressed students" in question:
        print("Total:", (df["depression_label"]==1).sum())

    elif "average anxiety" in question:
        print(round(df["anxiety_level"].mean(),2))

    else:
        print("Sorry, I don't know the answer. Try asking about average age, sleep, stress, anxiety, or depressed students.")
```

```python
import matplotlib.pyplot as plt
print("="*60)
print("🧠 Teen Mental Health Analytics Chatbot")
print("Ask questions about the dataset.")
print("Type 'help' to see available questions.")
print("Type 'exit' to quit.")
print("="*60)

while True:

    question = input("\nYou: ").lower()

    if question == "exit":
        print("👋 Thank you!")
        break

    elif question == "help":
        print("""
You can ask:

• How many students are there?
• Average age
• Average sleep hours
• Average stress level
• Average anxiety level
• Average addiction level
• Number of depressed students
• Depression percentage
• Highest stress student
• Highest addiction student
• Average sleep by gender
• Show top 5 stressed students
• Gender distribution
• Correlation between stress and anxiety
        """)

    elif "how many students" in question:
        print("Total Students:", len(df))

    elif "average age" in question:
        print("Average Age:", round(df["age"].mean(),2))

    elif "average sleep" in question:
        print("Average Sleep Hours:", round(df["sleep_hours"].mean(),2))

    elif "average stress" in question:
        print("Average Stress:", round(df["stress_level"].mean(),2))

    elif "average anxiety" in question:
        print("Average Anxiety:", round(df["anxiety_level"].mean(),2))

    elif "average addiction" in question:
        print("Average Addiction:", round(df["addiction_level"].mean(),2))

    elif "depressed students" in question:
        total = (df["depression_label"]==1).sum()
        print("Depressed Students:", total)

    elif "depression percentage" in question:
        percent = (df["depression_label"].mean())*100
        print("Depression Percentage:", round(percent,2),"%")

    elif "highest stress" in question:
        print(df.nlargest(5,"stress_level")[["age","gender","stress_level"]])

    elif "highest addiction" in question:
        print(df.nlargest(5,"addiction_level")[["age","gender","addiction_level"]])

    elif "average sleep by gender" in question:
        print(df.groupby("gender")["sleep_hours"].mean())

    elif "gender distribution" in question:
        print(df["gender"].value_counts())

    elif "correlation" in question:
        corr = df["stress_level"].corr(df["anxiety_level"])
        print("Correlation between Stress and Anxiety =", round(corr,3))
    elif "show histogram of sleep" in question:

        plt.hist(df["sleep_hours"], bins=10)

        plt.title("Sleep Hours")

        plt.show()

    elif "show stress distribution" in question:

        plt.hist(df["stress_level"])

        plt.show()

    elif "show gender chart" in question:

        df["gender"].value_counts().plot(kind="bar")

        plt.show()

    elif "show depression chart" in question:

        df["depression_label"].value_counts().plot(kind="pie",autopct="%1.1f%%")

        plt.show()

    else:
        print("Sorry, I couldn't understand.")
```

```python
df.nlargest(5, "addiction_level")
# SELECT *
#FROM df
#ORDER BY addiction_level DESC
#LIMIT 5;
```

```python
#SELECT COUNT(*)
#FROM df
#WHERE depression_label = 1;
(df["depression_label"] == 1).sum()
```

```python
import duckdb


result = duckdb.sql("""
SELECT *
FROM df
ORDER BY addiction_level DESC
LIMIT 5
""").df()

print(result)
```

```python
result = duckdb.sql("""
SELECT AVG(sleep_hours) AS Average_Sleep
FROM df
""").df()

print(result)
```

```python
result = duckdb.sql("""
SELECT gender,
AVG(stress_level) AS Avg_Stress
FROM df
GROUP BY gender
""").df()

print(result)
```

```python
result = duckdb.sql("""
SELECT COUNT(*) AS Depressed_Students
FROM df
WHERE depression_label = 1
""").df()

print(result)
```

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier

# Encode categorical columns
le_gender = LabelEncoder()
le_platform = LabelEncoder()
le_social = LabelEncoder()

df["gender"] = le_gender.fit_transform(df["gender"])
df["platform_usage"] = le_platform.fit_transform(df["platform_usage"])
df["social_interaction_level"] = le_social.fit_transform(df["social_interaction_level"])

# Features
features = [
    "age",
    "gender",
    "daily_social_media_hours",
    "sleep_hours",
    "academic_performance",
    "physical_activity",
    "stress_level",
    "anxiety_level",
    "addiction_level"
]

X = df[features]
y = df["depression_label"]

X_train,X_test,y_train,y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = RandomForestClassifier(random_state=42)

model.fit(X_train,y_train)
```

```python
while True:

    print("\nTeen Mental Health Prediction Chatbot")

    age = float(input("Age: "))

    gender = input("Gender (male/female): ")

    social_media = float(input("Daily Social Media Hours: "))

    sleep = float(input("Sleep Hours: "))

    academic = float(input("Academic Performance (0-4): "))

    physical = float(input("Physical Activity: "))

    stress = float(input("Stress Level (1-10): "))

    anxiety = float(input("Anxiety Level (1-10): "))

    addiction = float(input("Addiction Level (1-10): "))

    gender = le_gender.transform([gender])[0]

    user = pd.DataFrame([[

        age,
        gender,
        social_media,
        sleep,
        academic,
        physical,
        stress,
        anxiety,
        addiction

    ]], columns=features)

    prediction = model.predict(user)[0]

    probability = model.predict_proba(user)[0][1]

    print("\nPrediction")

    if prediction == 1:

        print("High Risk of Depression")

    else:

        print("Low Risk of Depression")

    print("Probability:",round(probability*100,2),"%")

    print("\nReasoning")

    if stress>=7:
        print("• High Stress")

    if anxiety>=7:
        print("• High Anxiety")

    if sleep<=5:
        print("• Low Sleep")

    if addiction>=7:
        print("• High Addiction")

    choice=input("\nContinue? (y/n): ")

    if choice.lower()=="n":
        break
```

```python
from openai import OpenAI


api_key = "YOUR_SECRET_TOKEN"

print(api_key[:10])

client = OpenAI(api_key=api_key)
```

```python
summary = f"""
Dataset Shape: {df.shape}

Columns:
{list(df.columns)}

Summary Statistics:
{df.describe().to_string()}
"""
```

```python
from openai import OpenAI

client = OpenAI(api_key="YOUR_SECRET_TOKEN")

print("AI Data Analyst Chatbot")
print("Type 'exit' to quit.\n")

while True:

    question = input("You: ")

    if question.lower() == "exit":
        break

    prompt = f"""
You are an expert Data Analyst.

Below is a summary of a Teen Mental Health dataset.

{summary}

Answer the user's question.

Question:
{question}
"""

    response = client.chat.completions.create(

        model="gpt-5.4-mini",

        messages=[

            {"role":"system",
             "content":"You are an experienced data analyst."},

            {"role":"user",
             "content":prompt}

        ]

    )

    print("\nAI:")

    print(response.choices[0].message.content)
```

## Key Learnings

- The notebook covers teen Mental Health Analytics Chatbot.
- The notebook covers dataset questions using Pandas.
- The notebook covers sQL queries using DuckDB.
- The notebook covers prediction chatbot using Random Forest.
- The notebook covers openAI API-based data analyst chatbot.
