from src.preprocess import read_fasta_with_labels
from src.features import generate_kmers_list, vectorize_kmers
from src.model import train_model

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

def main():
    # Step 1: Load data
    sequences, labels = read_fasta_with_labels("data/sequences.fasta")

    print("Total Sequences:", len(sequences))
    print("Labels:", labels)

    # Step 2: Feature Engineering (k-mers)
    kmers = generate_kmers_list(sequences, k=3)
    X = vectorize_kmers(kmers)

    print("Feature Shape:", X.shape)

    # Step 3: Train-Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, labels, test_size=0.3, random_state=42
    )

    # Step 4: Train Model
    model = train_model(X_train, y_train)

    # Step 5: Predict
    preds = model.predict(X_test)

    # Step 6: Evaluate
    accuracy = accuracy_score(y_test, preds)

    print("\n--- RESULTS ---")
    print("Accuracy:", accuracy)
    print("Predictions:", preds)
    print("Actual:", y_test)

    # Step 7: Show Example
    print("\n--- SAMPLE OUTPUT ---")
    print("Sample Sequence:", sequences[0])
    print("Sample k-mers:", kmers[0].split()[:10])


if __name__ == "__main__":
    main()