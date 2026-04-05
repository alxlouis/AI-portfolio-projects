from customer_churn_copilot.training import train_and_persist
from ml_monitoring_simulator.simulator import run_simulation
from policy_rag_assistant.evaluation import evaluate_system


def main() -> None:
    train_and_persist()
    evaluate_system()
    run_simulation()
    print("Portfolio artifacts generated for all three projects.")


if __name__ == "__main__":
    main()
