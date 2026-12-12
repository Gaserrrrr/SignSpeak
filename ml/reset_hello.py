import csv
from pathlib import Path

dataset = Path("dataset/signspeak_dataset.csv")
temp = Path("dataset/temp.csv")

with open(dataset, "r", newline="", encoding="utf-8") as source:
    reader = csv.DictReader(source)
    headers = reader.fieldnames

    with open(temp, "w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=headers)
        writer.writeheader()

        for row in reader:
            if row["label"] != "HELLO":
                writer.writerow(row)

temp.replace(dataset)

print("HELLO samples removed successfully.")