from sklearn.feature_extraction.text import CountVectorizer

# Generate k-mers for a single sequence
def get_kmers(sequence, k=3):
    return [sequence[i:i+k] for i in range(len(sequence) - k + 1)]

# Convert all sequences into k-mer strings
def generate_kmers_list(sequences, k=3):
    return [" ".join(get_kmers(seq, k)) for seq in sequences]

# Convert k-mers into numerical features
def vectorize_kmers(kmers_list):
    vectorizer = CountVectorizer()
    X = vectorizer.fit_transform(kmers_list)
    return X