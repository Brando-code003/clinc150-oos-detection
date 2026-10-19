import json

#expected number of examples in each split
EXPECTED = {
        "train": 15000,
        "val": 3000,
        "test": 4500,
        "oos_train": 250,
        "oos_val":100,
        "oos_test":1000,
}

def load_clinc150(path):
    with open(path) as f:
        data = json.load(f)
    return data


def check_sizes(data):
    for name, expected in EXPECTED.items():
        real = len(data[name])
        ok = real == expected
        print(name, real, expected, ok)

def split_xy(examples):
    # examples is a list of [sentence, label] pairs
    texts = [ex[0] for ex in examples] # position 0 = the sentence
    labels =[ex[1] for ex in examples] # position 1 = the label
    return texts, labels

if __name__ == "__main__":
    data = load_clinc150("data/raw/data_oos_plus.json")
    X_train, y_train = split_xy(data["train"])
    print(len(X_train), len(y_train))
    print(X_train[0], "->", y_train[0])
    check_sizes(data)

