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

if __name__ == "__main__":
    data = load_clinc150("data/raw/data_oos_plus.json")
    check_sizes(data)

