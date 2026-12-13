"""Raw and clean dataset schemas (architecture.md §4.1, §5.1)."""

DATASET_NAME = "ManikaSaini/zomato-restaurant-recommendation"
DATASET_SPLIT = "train"
SOURCE_CITY = "Bangalore"  # Confirmed in Phase 1 exploration: every row is a Bangalore restaurant.

# Raw columns the pipeline needs. If any is missing, the build fails (edge case P1-03).
RAW_REQUIRED_COLUMNS = [
    "name",
    "address",
    "location",
    "listed_in(city)",
    "listed_in(type)",
    "cuisines",
    "approx_cost(for two people)",
    "rate",
    "votes",
    "rest_type",
    "online_order",
    "book_table",
    "dish_liked",
]

# Raw columns we deliberately drop (large or not needed).
RAW_DROPPED_COLUMNS = ["url", "phone", "reviews_list", "menu_item"]

# Clean schema, in output column order.
CLEAN_COLUMNS = [
    "id",               # str   stable hash of normalized name + address
    "name",             # str   display name (encoding repaired, trimmed)
    "location",         # str   neighbourhood, display form
    "location_norm",    # str   lowercase, for matching
    "areas",            # list[str]  Zomato listing areas (from listed_in(city)), merged across duplicates
    "address",          # str
    "cuisines",         # list[str]  display form, e.g. ["North Indian", "Chinese"]
    "cuisines_norm",    # list[str]  lowercase, for matching
    "cost_for_two",     # Int64 (nullable) rupees
    "budget_band",      # str | None: low / medium / high
    "rating",           # float | NaN, 0-5, one decimal
    "is_new",           # bool  raw rate was "NEW"
    "votes",            # int
    "rest_type",        # str | None
    "online_order",     # bool
    "book_table",       # bool
    "categories",       # list[str]  merged listed_in(type)
    "dish_liked",       # str | None, truncated
]

# Build fails if fewer clean rows than this survive (edge case P1-67).
MIN_CLEAN_ROWS = 5000

DISH_LIKED_MAX_CHARS = 150
