"""Point d'entrée : exécute les étapes du pipeline via des arguments CLI."""

import argparse

from model_pipeline import (
    prepare_data,
    save_prepared_data,
    load_prepared_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
)


def main():
    parser = argparse.ArgumentParser(description="Pipeline ML - Churn")
    parser.add_argument("--prepare", action="store_true", help="Préparer les données")
    parser.add_argument(
        "--train", action="store_true", help="Entraîner et sauvegarder le modèle"
    )
    parser.add_argument(
        "--load", action="store_true", help="Vérifier le chargement du modèle"
    )
    parser.add_argument(
        "--evaluate", action="store_true", help="Évaluer le modèle sauvegardé"
    )
    args = parser.parse_args()

    if args.prepare:
        save_prepared_data(prepare_data())
        print("Données préparées.")

    if args.train:
        X_train, _, y_train, _, _ = load_prepared_data()
        model = train_model(X_train, y_train)
        save_model(model)

    if args.load:
        model = load_model()
        print(f"Modèle chargé : {type(model).__name__}")

    if args.evaluate:
        _, X_test, _, y_test, _ = load_prepared_data()
        evaluate_model(load_model(), X_test, y_test)

    if not any([args.prepare, args.train, args.load, args.evaluate]):
        parser.print_help()


if __name__ == "__main__":
    main()
