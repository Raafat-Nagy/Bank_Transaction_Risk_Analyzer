import os

import inquirer

from src.data import DataManager, TransactionCleaner
from src.features import FeatureBuilder
from src.report import ReportGenerator
from src.risk import RiskScorer, TransactionFlagger


class ConsoleApp:
    def __init__(self):
        self.raw_df = None
        self.cleaned_df = None
        self.features_df = None
        self.customer_risk_df = None
        self.flagged_tx_df = None
        self.stage = 1

    def clear_console(self):
        os.system("cls" if os.name == "nt" else "clear")

    def load_dataset(self):
        path = input("Enter dataset path: ")
        try:
            manager = DataManager()
            self.raw_df = manager.load_and_validate_data(path, nrows=10000)
            self.stage = 2
            print("Dataset loaded.")
        except Exception as e:
            print(f"Error loading dataset: {e}")

    def clean_data(self):
        if self.stage < 2:
            print("Load dataset first (Option 1)")
            return
        cleaner = TransactionCleaner(self.raw_df)
        self.cleaned_df = cleaner.clean()
        self.stage = 3
        print("Data cleaned.")

    def build_features(self):
        if self.stage < 3:
            print("Clean data first (Option 2)")
            return
        builder = FeatureBuilder(self.cleaned_df)
        self.features_df = builder.build_all_features()
        self.stage = 4
        print("Features built.")

    def score_customers(self):
        if self.stage < 4:
            print("Build features first (Option 3)")
            return
        scorer = RiskScorer(self.features_df)
        self.customer_risk_df = scorer.run()
        self.stage = 5
        print("Customers scored.")

    def flag_transactions(self):
        if self.stage < 5:
            print("Score customers first (Option 4)")
            return
        flagger = TransactionFlagger(self.customer_risk_df)
        self.flagged_tx_df = flagger.run_all_flags()
        self.stage = 6
        print("Transactions flagged.")

    def export_reports(self):
        if self.stage < 6:
            print("Flag transactions first (Option 5)")
            return
        os.makedirs("reports", exist_ok=True)
        reporter = ReportGenerator(self.flagged_tx_df, output_dir="reports")
        reporter.run_all_reports()
        self.stage = 7
        print("Reports exported to /reports")

    def display_summary(self):
        if self.stage < 7:
            print("Complete cleaning and flagging first (Options 1-5)")
            return
        try:
            with open("reports/report.txt", "r") as file:
                print(file.read())
        except FileNotFoundError:
            print("Error: File not found.")
        except Exception as e:
            print(f"An error occurred: {e}")

        self.stage = 8

    def run(self):
        options = [
            "Load dataset",
            "Clean and validate data",
            "Build features",
            "Score customers",
            "Flag suspicious transactions",
            "Export reports",
            "Display summary",
            "Exit",
        ]

        while True:
            self.clear_console()
            questions = [
                inquirer.List(
                    "choice",
                    message="Select an option:",
                    choices=options,
                    default=options[self.stage - 1],
                )
            ]
            answer = inquirer.prompt(questions)
            choice = answer["choice"]
            self.clear_console()

            if choice == "Load dataset":
                self.load_dataset()
            elif choice == "Clean and validate data":
                self.clean_data()
            elif choice == "Build features":
                self.build_features()
            elif choice == "Score customers":
                self.score_customers()
            elif choice == "Flag suspicious transactions":
                self.flag_transactions()
            elif choice == "Export reports":
                self.export_reports()
            elif choice == "Display summary":
                self.display_summary()
            elif choice == "Exit":
                print("Goodbye!")
                break

            input("\nPress Enter To Return To The Menu...")
