import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.progress import track
import time
from question import questions


console = Console()


# Data Preparation
data = pd.read_csv('major_observation.csv')

df = data.drop(columns=['Observation'])

# encode 
X = df.drop(columns=['Major'])
X = X.apply(lambda col: np.where(col == 'yes', 1, 0))

label_encoder = LabelEncoder()
y = label_encoder.fit_transform(df['Major'])


# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# Train Model
dt_model = DecisionTreeClassifier(random_state=42)
dt_model.fit(X_train, y_train)

# model accuracy
y_pred = dt_model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)


# User Interaction

def ask_questions():
    responses = []
    console.print(
        "\n[bold yellow]Please answer the following questions with 'yes' or 'no':[/bold yellow]\n")

    for q in questions:
        while True:
            answer = console.input(
                f"[cyan]{q}[/cyan] (yes/no): ").strip().lower()
            if answer in ['yes', 'no']:
                responses.append(answer)
                break
            else:
                console.print(
                    "[red]Invalid input.[/red] Please type 'yes' or 'no'.")
    return responses


def convert_responses(responses):
    return [1 if r == 'yes' else 0 for r in responses]


def predict_major(user_responses):
    # Convert user responses to a DataFrame with the same columns as X_train
    formatted_df = pd.DataFrame([user_responses], columns=X_train.columns)
    # print(f'Formatting data:\n{formatted_df}')

    # Predict using the model
    prediction = dt_model.predict(formatted_df)[0]
    # print(f'Prediction (encoded): {prediction}')

    # Convert numeric label back to original major
    return label_encoder.inverse_transform([prediction])[0]


# Menu
def main_menu():
    while True:
        console.rule("[bold blue]Main Menu[/bold blue]")
        console.print("[1] 🎓 Get Major Recommendation")
        console.print("[2] ❌ Exit\n")

        choice = console.input(
            "[bold green]Enter your choice:[/bold green] ").strip()

        if choice == "1":
            responses = ask_questions()
            formatted = convert_responses(responses)

            console.print(
                "\n[bold cyan]Processing your answers...[/bold cyan]\n")
            for step in track(range(20), description="Analyzing..."):
                time.sleep(0.05)

            predicted_major = predict_major(formatted)

            console.print(Panel.fit(
                f"🎓 [bold magenta]Predicted Major:[/bold magenta] {predicted_major}",
                border_style="green",
                padding=(1, 2),
                title="Result"
            ))

        elif choice == "2":
            console.print(Panel.fit(
                "👋 Thank you for using the Major Recommendation System!\n[bold yellow]Goodbye and good luck on your journey![/bold yellow]",
                border_style="red",
                padding=(1, 2),
                title="Exit"
            ))
            break
        else:
            console.print("[red]Invalid option. Please choose 1 or 2.[/red]\n")


# Run
if __name__ == "__main__":
    main_menu()
