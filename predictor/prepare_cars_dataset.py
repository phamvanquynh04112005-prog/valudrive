from pathlib import Path
import re
from datetime import datetime

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
INR_TO_MILLION_VND = 0.0003
CURRENT_YEAR = datetime.now().year
PRICE_SOURCE_COLUMN = "nguon_gia"
PRICE_SOURCE_REAL = "gia_giao_dich_thuc"
PRICE_SOURCE_ESTIMATED = "gia_uoc_luong"
BASE_OUTPUT_COLUMNS = [
    "hang_xe",
    "ten_xe",
    "nam_san_xuat",
    "km_da_di",
    "nhien_lieu",
    "hop_so",
    "tinh_trang",
    "so_chu_so_huu",
    "xuat_xu",
    "mau_xe",
    "gia_goc_trieu_vnd",
    "gia_ban_trieu_vnd",
]
OUTPUT_COLUMNS = BASE_OUTPUT_COLUMNS + [PRICE_SOURCE_COLUMN]


def read_csv(path, **kwargs):
    for encoding in ("utf-8-sig", "utf-8", "cp1258", "latin1"):
        try:
            return pd.read_csv(path, encoding=encoding, **kwargs)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(path, encoding="latin1", **kwargs)


def mark_price_source(dataframe, default=PRICE_SOURCE_ESTIMATED):
    """Keep explicit provenance and never present an estimated label as real."""
    dataframe = dataframe.copy()
    if PRICE_SOURCE_COLUMN not in dataframe.columns:
        dataframe[PRICE_SOURCE_COLUMN] = default

    allowed_sources = {PRICE_SOURCE_REAL, PRICE_SOURCE_ESTIMATED}
    dataframe[PRICE_SOURCE_COLUMN] = (
        dataframe[PRICE_SOURCE_COLUMN].astype("string").str.strip()
    )
    invalid_source = ~dataframe[PRICE_SOURCE_COLUMN].isin(allowed_sources)
    if invalid_source.any():
        dataframe.loc[invalid_source, PRICE_SOURCE_COLUMN] = default
    return dataframe


def remove_future_vehicles(dataframe, current_year=CURRENT_YEAR):
    """Remove rows whose manufacturing year is later than the training year."""
    dataframe = dataframe.copy()
    dataframe["nam_san_xuat"] = pd.to_numeric(
        dataframe["nam_san_xuat"], errors="coerce"
    )
    invalid_year = dataframe["nam_san_xuat"].isna()
    future_year = dataframe["nam_san_xuat"] > current_year
    removed_count = int((invalid_year | future_year).sum())
    if removed_count:
        print(
            f"Removing {removed_count} rows with invalid/future manufacturing years "
            f"(training year: {current_year})"
        )
    dataframe = dataframe.loc[~invalid_year & ~future_year].copy()
    dataframe["nam_san_xuat"] = dataframe["nam_san_xuat"].astype(int)
    return dataframe


def norm_text(value):
    return re.sub(r"[^a-z0-9]+", " ", str(value).lower()).strip()


def model_key(value):
    value = norm_text(value)
    return value.split()[0] if value else ""


def depreciation(year, km):
    age = max(CURRENT_YEAR - int(year), 0)
    age_factor = max(0.22, 1 - age * 0.075)
    km_factor = max(0.72, 1 - min(float(km), 350_000) / 900_000)
    return age_factor * km_factor


def map_fuel(value):
    value = norm_text(value)
    if "electric" in value:
        return "Điện"
    if "hybrid" in value:
        return "Hybrid"
    if "diesel" in value:
        return "Dầu"
    return "Xăng"


def map_transmission(value):
    value = norm_text(value)
    if "manual" in value:
        return "Số sàn"
    if "cvt" in value:
        return "CVT"
    return "Tự động"


def map_condition(stock_type, year, km):
    stock_type = norm_text(stock_type)
    age = max(CURRENT_YEAR - int(year), 0)
    if "new" in stock_type or km < 1_000:
        return "Mới"
    if age <= 3 and km < 60_000:
        return "Như mới"
    if age <= 7 and km < 140_000:
        return "Rất tốt"
    if age <= 12 and km < 240_000:
        return "Tốt"
    return "Đã qua sử dụng"


def map_owner(stock_type):
    return 1 if "new" in norm_text(stock_type) else 2


def map_color(value):
    value = norm_text(value)
    color_map = {
        "black": "Đen",
        "white": "Trắng",
        "gray": "Xám",
        "grey": "Xám",
        "silver": "Bạc",
        "red": "Đỏ",
        "blue": "Xanh",
        "brown": "Nâu",
        "green": "Xanh lá",
        "gold": "Vàng",
        "orange": "Cam",
        "yellow": "Vàng",
    }
    for token, color in color_map.items():
        if token in value:
            return color
    return "Khác"


def build_price_maps(vietnam_df, india_df):
    vietnam_df = vietnam_df.copy()
    vietnam_df["pair"] = list(zip(vietnam_df["hang_xe"], vietnam_df["ten_xe"]))
    vietnam_df["sale_ratio"] = (
        vietnam_df["gia_ban_trieu_vnd"] / vietnam_df["gia_goc_trieu_vnd"]
    ).clip(0.12, 1.05)

    india_df = india_df.copy()
    india_df["simple_model"] = india_df["Model"].map(model_key)
    india_df["selling_million_vnd"] = (
        pd.to_numeric(india_df["Selling_Price"], errors="coerce") * INR_TO_MILLION_VND
    )

    return {
        "vn_original_by_pair": vietnam_df.groupby("pair")["gia_goc_trieu_vnd"].median().to_dict(),
        "vn_sale_by_pair_year": vietnam_df.groupby(["hang_xe", "ten_xe", "nam_san_xuat"])[
            "gia_ban_trieu_vnd"
        ].median().to_dict(),
        "vn_ratio_by_pair": vietnam_df.groupby("pair")["sale_ratio"].median().to_dict(),
        "vn_original_by_brand": vietnam_df.groupby("hang_xe")["gia_goc_trieu_vnd"].median().to_dict(),
        "vn_ratio_by_brand": vietnam_df.groupby("hang_xe")["sale_ratio"].median().to_dict(),
        "vn_global_original": float(vietnam_df["gia_goc_trieu_vnd"].median()),
        "vn_global_ratio": float(vietnam_df["sale_ratio"].median()),
        "india_sale_by_brand_model": india_df.groupby(["Brand", "simple_model"])[
            "selling_million_vnd"
        ].median().dropna().to_dict(),
        "india_sale_by_brand": india_df.groupby("Brand")["selling_million_vnd"].median().dropna().to_dict(),
    }


def estimate_prices(row, maps):
    brand = str(row["make"]).strip()
    model = str(row["model"]).strip()
    year = int(row["year"])
    km = int(row["km_da_di"])
    pair = (brand, model)

    original = maps["vn_original_by_pair"].get(pair)
    if original is not None:
        sale = maps["vn_sale_by_pair_year"].get((brand, model, year))
        if sale is None:
            ratio = maps["vn_ratio_by_pair"].get(pair, maps["vn_global_ratio"])
            sale = float(original) * ratio * depreciation(year, km) / max(
                depreciation(2020, 80_000), 0.01
            )
        return round(float(original), 2), round(max(float(sale), float(original) * 0.12), 2)

    india_sale = maps["india_sale_by_brand_model"].get((brand, model_key(model)))
    if india_sale is None:
        india_sale = maps["india_sale_by_brand"].get(brand)

    if india_sale is not None:
        sale = float(india_sale) * depreciation(year, km) / max(depreciation(2016, 80_000), 0.01)
        original = max(sale / max(depreciation(year, km), 0.2), sale * 1.25)
        return round(original, 2), round(max(sale, original * 0.12), 2)

    original = maps["vn_original_by_brand"].get(brand, maps["vn_global_original"])
    ratio = maps["vn_ratio_by_brand"].get(brand, maps["vn_global_ratio"])
    sale = float(original) * ratio * depreciation(year, km) / max(depreciation(2020, 80_000), 0.01)
    return round(float(original), 2), round(max(float(sale), float(original) * 0.12), 2)


def main():
    cars_path = BASE_DIR / "cars_dataset.csv"
    vietnam_path = BASE_DIR / "car_price_vietnam.csv"
    india_path = BASE_DIR / "Car Price.csv"
    cars = read_csv(cars_path)

    if not set(BASE_OUTPUT_COLUMNS).issubset(cars.columns):
        if not vietnam_path.exists() or not india_path.exists():
            raise FileNotFoundError(
                "Raw conversion requires car_price_vietnam.csv and Car Price.csv"
            )
        vietnam = read_csv(vietnam_path)
        india = read_csv(india_path)

        cars = cars.dropna(subset=["year", "make", "model"]).copy()
        cars["year"] = pd.to_numeric(cars["year"], errors="coerce")
        cars["mileage"] = pd.to_numeric(cars["mileage"], errors="coerce").fillna(0)
        cars = cars.dropna(subset=["year"])
        cars["year"] = cars["year"].astype(int)
        cars["km_da_di"] = np.round(cars["mileage"] * 1.60934).astype(int)

        maps = build_price_maps(vietnam, india)
        prices = cars.apply(lambda row: estimate_prices(row, maps), axis=1, result_type="expand")
        prices.columns = ["gia_goc_trieu_vnd", "gia_ban_trieu_vnd"]

        cars = pd.DataFrame(
            {
                OUTPUT_COLUMNS[0]: cars["make"].astype(str).str.strip(),
                OUTPUT_COLUMNS[1]: cars["model"].astype(str).str.strip(),
                OUTPUT_COLUMNS[2]: cars["year"],
                OUTPUT_COLUMNS[3]: cars["km_da_di"],
                OUTPUT_COLUMNS[4]: cars["fuelType"].map(map_fuel),
                OUTPUT_COLUMNS[5]: cars["transmission"].map(map_transmission),
                OUTPUT_COLUMNS[6]: [
                    map_condition(stock_type, year, km)
                    for stock_type, year, km in zip(cars["stockType"], cars["year"], cars["km_da_di"])
                ],
                OUTPUT_COLUMNS[7]: cars["stockType"].map(map_owner),
                OUTPUT_COLUMNS[8]: "Nhập khẩu",
                OUTPUT_COLUMNS[9]: cars["exteriorColor"].map(map_color),
                OUTPUT_COLUMNS[10]: prices["gia_goc_trieu_vnd"],
                OUTPUT_COLUMNS[11]: prices["gia_ban_trieu_vnd"],
                PRICE_SOURCE_COLUMN: PRICE_SOURCE_ESTIMATED,
            }
        )

        cars = cars.dropna()
    else:
        cars = mark_price_source(cars)
        cars = cars.loc[:, OUTPUT_COLUMNS]

    if vietnam_path.exists():
        vietnam = mark_price_source(read_csv(vietnam_path))
        vietnam = vietnam.loc[:, OUTPUT_COLUMNS].dropna(
            subset=["hang_xe", "ten_xe"]
        )
        vietnam["hang_xe"] = vietnam["hang_xe"].astype(str).str.strip()
        vietnam["ten_xe"] = vietnam["ten_xe"].astype(str).str.strip()
        vietnam["pair"] = list(zip(vietnam["hang_xe"], vietnam["ten_xe"]))

        existing_pairs = set(
            zip(
                cars["hang_xe"].astype(str).str.strip(),
                cars["ten_xe"].astype(str).str.strip(),
            )
        )
        missing_rows = vietnam[~vietnam["pair"].isin(existing_pairs)].drop(
            columns=["pair"]
        )

        if not missing_rows.empty:
            print(
                f"Appending {len(missing_rows)} missing rows from "
                "car_price_vietnam.csv"
            )
            cars = pd.concat([cars, missing_rows], ignore_index=True, sort=False)
            cars = cars.drop_duplicates().reset_index(drop=True)
        else:
            print(
                "cars_dataset.csv already contains all brand/model pairs from "
                "car_price_vietnam.csv"
            )

    cars = mark_price_source(cars)
    cars = remove_future_vehicles(cars)
    cars = cars.loc[:, OUTPUT_COLUMNS].drop_duplicates().reset_index(drop=True)
    cars.to_csv(cars_path, index=False, encoding="utf-8-sig")
    source_counts = cars[PRICE_SOURCE_COLUMN].value_counts().to_dict()
    print(f"Wrote {len(cars)} rows and {len(cars.columns)} columns to cars_dataset.csv")
    print(f"Price source counts: {source_counts}")


if __name__ == "__main__":
    main()
