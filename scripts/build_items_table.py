"""Transcribe manual Appendix 1 (the 100 Lex items) into configs/items.csv, with a coarse category.

Item order = clip number in the filenames (`..._Lex_037` is item 37, "Pink"; verified against the
burned-in banner of the clips). Categories are ours, used later for per-category analysis.
"""
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "configs" / "items.csv"

WORDS = [
    "Moon", "Monkey", "Bird", "Chicken", "Dog", "Cat", "Sign language interpreter", "Water",
    "Apple", "Grapes", "Onion", "Potato", "Carrot", "Ramen", "Salt", "Sugar", "Soy sauce", "Soba",
    "Japanese distilled spirit", "Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday",
    "Saturday", "8 months", "8 years", "Red", "White", "Black", "Yellow", "Green", "Blue", "Tea",
    "Purple", "Pink", "Gold", "Silver", "Movie", "Manga", "News", "TV", "School for the deaf",
    "School dormitory", "Bus", "Tree", "Fire", "Tax", "Menstruation", "Life", "Hobby", "Soil",
    "Travel", "Japan", "America", "8", "United Kingdom", "11", "France", "25", "Italy", "14",
    "Australia", "18", "Korea", "12", "China", "20", "Nara", "10", "Gunma", "13", "Okinawa", "15",
    "Old man", "Old woman", "Father", "Mother", "Son", "Daughter", "Grandfather", "Grandmother",
    "Arithmetic", "Japanese (national) language", "Science class", "Social studies", "English",
    "Sport", "Physical education", "Money", "8 yen", "West", "80 yen", "East", "800 yen", "South",
    "8000 yen", "North", "80000 yen",
]

# item number -> category
CATEGORY_BY_ITEM: dict[int, str] = {}
for cat, items in {
    "nature": [1, 47, 48, 53],
    "animals": [2, 3, 4, 5, 6],
    "food_drink": [8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 35],
    "days": [20, 21, 22, 23, 24, 25, 26],
    "colors": [29, 30, 31, 32, 33, 34, 36, 37, 38, 39],
    "media": [40, 41, 42, 43],
    "school": [44, 45, 84, 85, 86, 87, 88, 89, 90],
    "places_countries": [55, 56, 58, 60, 62, 64, 66, 68, 70, 72, 74],
    "numbers_time": [27, 28, 57, 59, 61, 63, 65, 67, 69, 71, 73, 75],
    "family_people": [7, 76, 77, 78, 79, 80, 81, 82, 83],
    "money": [91, 92, 94, 96, 98, 100],
    "directions": [93, 95, 97, 99],
    "other": [46, 49, 50, 51, 52, 54],
}.items():
    for i in items:
        CATEGORY_BY_ITEM[i] = cat


def main() -> None:
    assert len(WORDS) == 100
    assert sorted(CATEGORY_BY_ITEM) == list(range(1, 101)), "every item needs exactly one category"
    df = pd.DataFrame({"item_id": range(1, 101), "word": WORDS})
    df["category"] = df.item_id.map(CATEGORY_BY_ITEM)
    df.to_csv(OUT, index=False)
    print(df.category.value_counts().to_dict())


if __name__ == "__main__":
    main()
