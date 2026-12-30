# Predict from the command line using the production artifacts

from app.services.prediction import prediction_service


def main():
    print("=" * 60)
    print("BitTorch Inference")
    print("=" * 60)

    if not prediction_service.load_model():
        raise SystemExit("No model found. Run 'python main.py' to train first.")

    pred = prediction_service.predict_next_day()
    if pred is None:
        raise SystemExit("Not enough recent data to predict.")

    print(f"\nCurrent price:     ${pred['current_price']:,.2f}")
    print(f"Predicted price:   ${pred['predicted_price']:,.2f}")
    print(f"Expected change:   {pred['change_percent']:+.2f}%")
    print(f"Direction:         {pred['direction'].upper()}")
    print(f"Signal strength:   {pred['confidence']:.2f}")
    print(f"Model agreement:   {pred['model_agreement']:.2f}")

    print("\n" + "-" * 60)
    print("NOTE: Research tool only, not financial advice.")
    print("-" * 60)


if __name__ == "__main__":
    main()
