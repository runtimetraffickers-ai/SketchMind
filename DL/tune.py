import optuna
import json
import matplotlib.pyplot as plt

from DL.train import train


# Try different classifier hyperparameters
def classifier_objective(trial):

    lr = trial.suggest_float(
        "lr", 0.0001, 0.003, log=True
    )

    batch_size = trial.suggest_categorical(
        "batch_size", [32, 64, 128]
    )

    hidden_size = trial.suggest_categorical(
        "hidden_size", [64, 128, 256]
    )

    dropout = trial.suggest_float(
        "dropout", 0.1, 0.5, step=0.1
    )

    print("Trial Number:", trial.number)

    print("Learning Rate:", lr)
    print("Batch Size:", batch_size)
    print("Hidden Size:", hidden_size)
    print("Dropout:", dropout)

    best_loss = train(
        model_type="classifier",
        epochs=5,
        batch_size=batch_size,
        lr=lr,
        hidden_size=hidden_size,
        dropout=dropout,
        patience=3,
        trial=trial
    )

    return best_loss


# Save the best parameters
def save_parameters(study):

    best_params = study.best_params

    with open("best_classifier.json", "w") as file:

        json.dump(best_params, file, indent=4)

    print("Best parameters saved successfully")


# Display optimization results
def show_results(study):

    print("------------------------------")

    print("Total trials:", len(study.trials))

    print("Best trial:", study.best_trial.number)

    print("Best validation loss:", study.best_value)

    print("Best hyperparameters:")

    for name, value in study.best_params.items():

        print(name, "=", value)


# Plot optimization history
def plot_results(study):

    optuna.visualization.matplotlib.plot_optimization_history(
        study
    )

    plt.tight_layout()

    plt.savefig("classifier_optimization.png")

    plt.show()

    optuna.visualization.matplotlib.plot_param_importances(
        study
    )

    plt.tight_layout()

    plt.savefig("classifier_importance.png")

    plt.show()

def train_best_classifier():

    with open("best_classifier.json", "r") as file:

        params = json.load(file)

    print("Training with best hyperparameters")

    print(params)

    train(
        model_type="classifier",
        epochs=10,
        batch_size=params["batch_size"],
        lr=params["lr"],
        hidden_size=params["hidden_size"],
        dropout=params["dropout"],
        patience=5
    )

def generator_objective(trial):

    lr = trial.suggest_float(
        "lr", 0.0003, 0.003, log=True
    )

    batch_size = trial.suggest_categorical(
        "batch_size", [64, 128]
    )

    hidden_size = trial.suggest_categorical(
        "hidden_size", [128, 256, 512]
    )

    latent_size = trial.suggest_categorical(
        "latent_size", [16, 32, 64]
    )

    embedding_size = trial.suggest_categorical(
        "embedding_size", [16, 32, 64]
    )

    beta = trial.suggest_categorical(
        "beta", [0.1, 0.3, 0.5, 1.0]
    )

    print("Generator Trial:", trial.number)
    print("Learning Rate:", lr)
    print("Batch Size:", batch_size)
    print("Hidden Size:", hidden_size)
    print("Latent Size:", latent_size)
    print("Embedding Size:", embedding_size)
    print("Beta:", beta)

    best_loss = train(
        model_type="generator",
        epochs=5,
        batch_size=batch_size,
        lr=lr,
        hidden_size=hidden_size,
        latent_size=latent_size,
        embedding_size=embedding_size,
        beta=beta,
        patience=3,
        trial=trial
    )

    return best_loss
def tune_generator():

    sampler = optuna.samplers.TPESampler(
        seed=42,
        n_startup_trials=4
    )

    pruner = optuna.pruners.MedianPruner(
        n_startup_trials=4,
        n_warmup_steps=2
    )

    study = optuna.create_study(
        study_name="SketchMind_Generator",
        direction="minimize",
        sampler=sampler,
        pruner=pruner,
        storage="sqlite:///optuna.db",
        load_if_exists=True
    )

    remaining_trials = 10 - len(study.trials)

    if remaining_trials > 0:

        study.optimize(
            generator_objective,
            n_trials=remaining_trials
        )

    show_results(study)

    with open("best_generator.json", "w") as file:

        json.dump(study.best_params, file, indent=4)

    print("Best generator parameters saved successfully")

    optuna.visualization.matplotlib.plot_optimization_history(
        study
    )

    plt.tight_layout()

    plt.savefig("generator_optimization.png")

    plt.show()

    optuna.visualization.matplotlib.plot_param_importances(
        study
    )

    plt.tight_layout()

    plt.savefig("generator_importance.png")

    plt.show()

def train_best_generator():

    with open("best_generator.json", "r") as file:

        params = json.load(file)

    print("Training generator with best parameters")

    print(params)

    train(
        model_type="generator",
        epochs=25,
        batch_size=params["batch_size"],
        lr=params["lr"],
        hidden_size=params["hidden_size"],
        latent_size=params["latent_size"],
        embedding_size=params["embedding_size"],
        beta=params["beta"],
        patience=5
    )
if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "model",
        choices=[
            "classifier",
            "generator",
            "best_classifier",
            "best_generator"
        ]
    )

    args = parser.parse_args()

    if args.model == "classifier":

        sampler = optuna.samplers.TPESampler(
            seed=42,
            n_startup_trials=4
        )

        pruner = optuna.pruners.MedianPruner(
            n_startup_trials=4,
            n_warmup_steps=2
        )

        study = optuna.create_study(
            study_name="SketchMind_Classifier",
            direction="minimize",
            sampler=sampler,
            pruner=pruner,
            storage="sqlite:///optuna.db",
            load_if_exists=True
        )

        remaining_trials = 10 - len(study.trials)

        if remaining_trials > 0:

            study.optimize(
                classifier_objective,
                n_trials=remaining_trials
            )

        show_results(study)
        save_parameters(study)
        plot_results(study)

    elif args.model == "generator":

        tune_generator()

    elif args.model == "best_classifier":

        train_best_classifier()

    elif args.model == "best_generator":

        train_best_generator()