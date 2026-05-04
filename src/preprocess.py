from Bio import SeqIO

def read_fasta_with_labels(file_path):
    sequences = []
    labels = []

    for record in SeqIO.parse(file_path, "fasta"):
        seq = str(record.seq)
        header = record.description

        # IMPORTANT: check non_promoter first
        if "non_promoter" in header:
            label = 0
        else:
            label = 1

        sequences.append(seq)
        labels.append(label)

    return sequences, labels