"""
Expand commodity_data.csv (53 -> 100 rows) and packaging_materials.csv (20 -> 32 rows)
with additional food science, barrier, puncture, cost, and sustainability features.
Preserves all existing rows, IDs, and column names for full backward compatibility.
"""

import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")


NEW_COMMODITIES = [
    # Fresh Produce & Herbs
    ("Avocado", "Fruits", "Tropical", 73.2, 15.0, 6.4, "High", 45, 5, 14, 180, 7, 90, "High", "High", "chilled", "High fat fruit; ripening triggered by ethylene; chilling injury below 5C"),
    ("Blueberry", "Fruits", "Berry", 84.2, 0.3, 3.2, "Moderate", 18, 3, 14, 365, 0, 95, "Low", "Moderate", "chilled", "Ventilated clamshell or rPET tray; high CO2 inhibits Botrytis mold"),
    ("Asparagus", "Vegetables", "Stem", 93.2, 0.1, 6.3, "Very High", 140, 2, 10, 365, 2, 95, "Low", "High", "chilled", "Extremely high respiration; micro-perforated film prevents anaerobic off-odor"),
    ("Coriander Leaves", "Vegetables", "Herb", 92.2, 0.5, 6.2, "Very High", 160, 1, 7, 180, 0, 98, "Low", "High", "chilled", "Anti-fog micro-perforated PP preserves turgor and prevents yellowing"),
    ("Mint Leaves", "Vegetables", "Herb", 85.0, 0.7, 6.3, "Very High", 150, 1, 7, 180, 0, 98, "Low", "High", "chilled", "High respiration and aroma loss; perforated breathable film recommended"),
    ("Okra", "Vegetables", "Pod", 89.6, 0.2, 6.0, "High", 60, 3, 10, 365, 8, 95, "Low", "High", "chilled", "Chilling injury below 7C; prone to bruising and moisture loss"),
    ("Green Chili", "Vegetables", "Fruit Vegetable", 88.0, 0.4, 5.5, "Moderate", 20, 5, 21, 365, 8, 92, "Low", "Moderate", "chilled", "Ventilated bags prevent condensation and anthracnose rot"),
    ("Ginger", "Vegetables", "Rhizome", 78.9, 0.8, 6.0, "Very Low", 4, 30, 90, 365, 13, 65, "Low", "Low", "ambient", "Needs breathable mesh or kraft packaging to prevent mold"),
    ("Fresh Cut Salad Mix", "Vegetables", "Leafy Green", 93.5, 0.3, 6.3, "Very High", 180, 1, 7, 90, 2, 98, "Low", "High", "chilled", "Anti-fog micro-perforated MAP film essential to prevent browning"),
    ("Pomegranate Arils", "Fruits", "Fresh Cut", 78.0, 1.2, 3.6, "Moderate", 15, 2, 10, 180, 4, 95, "Low", "Low", "chilled", "rPET clamshell or MAP tray preserves color and prevents drying"),
    ("Lychee", "Fruits", "Tropical", 81.8, 0.4, 4.7, "Moderate", 20, 3, 14, 180, 4, 92, "Low", "Moderate", "chilled", "Rapid pericarp browning if moisture drops; high-RH perforated pack"),
    ("Kiwi", "Fruits", "Temperate", 83.1, 0.5, 3.4, "Low", 6, 14, 90, 365, 0, 95, "Low", "Very High", "chilled", "Extremely sensitive to trace ethylene; softens prematurely"),
    ("Pear", "Fruits", "Temperate", 83.9, 0.1, 3.8, "Low", 8, 10, 90, 365, 0, 92, "High", "High", "chilled", "CA storage extends life; sensitive to CO2 injury above 2%"),
    ("Peach", "Fruits", "Stone Fruit", 88.9, 0.3, 3.7, "Moderate", 22, 3, 14, 240, 0, 95, "High", "High", "chilled", "Softens rapidly at ambient; ventilated tray prevents bruising"),
    ("Coconut (Fresh)", "Fruits", "Nut", 47.0, 33.5, 6.2, "Very Low", 2, 60, 120, 365, 13, 80, "Low", "Low", "ambient", "Jute or ventilated corrugated box for whole nuts"),
    # Dairy & Fermented
    ("Butter", "Dairy", "Fat", 16.0, 81.0, 6.2, "NA", 0, 7, 90, 365, 4, "NA", "No", "No", "chilled", "High fat; light and oxygen barrier essential to prevent rancidity"),
    ("Ghee", "Dairy", "Clarified Fat", 0.2, 99.5, 6.5, "NA", 0, 270, 365, 730, 25, 60, "No", "No", "ambient", "Nearly 100% fat; glass, tinplate, or Alu-lam required for UV/O2 protection"),
    ("Cream Cheese", "Dairy", "Soft Cheese", 54.0, 34.0, 4.6, "NA", 0, 2, 45, 180, 4, "NA", "No", "No", "chilled", "Oxygen barrier thermoformed PP/EVOH tub with foil lid"),
    ("Mozzarella", "Dairy", "Semi-Soft Cheese", 50.0, 22.0, 5.4, "NA", 0, 2, 30, 180, 4, "NA", "No", "No", "chilled", "Vacuum pouch or brine MAP pack prevents mold and drying"),
    ("Ice Cream", "Dairy", "Frozen Dessert", 61.0, 11.0, 6.5, "NA", 0, 0, 1, 180, -18, "NA", "No", "No", "frozen", "Freeze-grade HDPE/PP tub or coated paperboard prevents freezer burn"),
    ("Tofu", "Plant Protein", "Soy", 84.0, 4.8, 6.0, "NA", 0, 1, 14, 90, 4, "NA", "No", "No", "chilled", "Water-packed thermoformed PET/PP tray with high-barrier lidding film"),
    # Meat, Poultry & Seafood
    ("Mutton", "Meat and Poultry", "Red Meat", 72.0, 9.0, 5.8, "NA", 0, 1, 7, 365, 2, "NA", "No", "No", "chilled", "High O2 MAP keeps cherry-red myoglobin color; VSP extends chilled life"),
    ("Smoked Salmon", "Seafood", "Cured Fish", 65.0, 10.0, 6.1, "NA", 0, 1, 21, 180, 2, "NA", "No", "No", "chilled", "Vacuum skin pack (VSP) or BOPA/PE pouch prevents lipid oxidation"),
    ("Dry Fish", "Seafood", "Dried", 18.0, 6.0, 6.3, "NA", 0, 90, 180, 365, 25, 60, "No", "No", "ambient", "Sharp bones require high puncture resistance; moisture and odor barrier key"),
    ("Frozen Prawns", "Seafood", "Shellfish", 78.0, 1.0, 6.8, "NA", 0, 0, 2, 365, -18, "NA", "No", "No", "frozen", "PET/PE or LDPE freeze-grade pouch with puncture resistance"),
    ("Sausages", "Meat and Poultry", "Processed Meat", 58.0, 22.0, 6.0, "NA", 0, 2, 30, 180, 4, "NA", "No", "No", "chilled", "PA/PE or EVOH vacuum/MAP pack prevents oxidation and slime"),
    # Grains, Pulses & Flours
    ("Basmati Rice", "Grains", "Cereal", 11.5, 0.8, 6.5, "NA", 0, 365, 730, 1825, 25, 60, "No", "No", "ambient", "Aroma retention and moisture/pest barrier; BOPP/woven or PET/PE"),
    ("Rolled Oats", "Grains", "Cereal", 9.0, 7.0, 6.4, "NA", 0, 270, 365, 730, 25, 60, "No", "No", "ambient", "Moderate fat requires oxygen + moisture barrier to prevent rancidity"),
    ("Chickpeas", "Pulses", "Legume", 11.0, 6.0, 6.4, "NA", 0, 365, 730, 1825, 25, 65, "No", "No", "ambient", "Moisture and weevil barrier; kraft or woven PP/LDPE liner"),
    ("Millet", "Grains", "Cereal", 11.0, 4.2, 6.4, "NA", 0, 180, 365, 730, 25, 60, "No", "No", "ambient", "Higher fat than rice; moisture + oxygen barrier extends flour/grain life"),
    ("Besan Flour", "Grains", "Flour", 10.5, 6.0, 6.2, "NA", 0, 120, 270, 540, 25, 60, "No", "No", "ambient", "Moisture and insect barrier critical; Met-PET or BOPP/LDPE"),
    # Nuts, Seeds & Dry Fruits
    ("Walnuts", "Tree Nuts", "Nuts", 4.1, 65.0, 6.3, "NA", 0, 60, 180, 365, 20, 60, "No", "No", "ambient", "Extremely high polyunsaturated fat; ultra-low OTR + UV barrier + N2 flush"),
    ("Pistachios", "Tree Nuts", "Nuts", 4.4, 45.0, 6.4, "NA", 0, 90, 240, 540, 20, 60, "No", "No", "ambient", "High fat + sharp shell edges; puncture-resistant Met-PET/PE or BOPA/PE"),
    ("Raisins", "Fruits", "Dried Fruit", 15.4, 0.5, 3.8, "NA", 0, 180, 365, 730, 20, 60, "No", "No", "ambient", "Hygroscopic; moisture barrier prevents sugar crystallization and clumping"),
    ("Dates", "Fruits", "Dried Fruit", 20.5, 0.2, 5.5, "NA", 0, 180, 365, 730, 20, 60, "No", "No", "ambient", "Moisture and insect exclusion; PET/PE or rPET tray with heat seal"),
    ("Roasted Peanuts", "Oil Seeds", "Nuts", 2.0, 49.0, 6.2, "NA", 0, 90, 180, 365, 25, 60, "No", "No", "ambient", "Roasted oils oxidize fast; N2 flush in Met-BOPP or Alu-lam"),
    # Snacks, Bakery & Confectionery
    ("Dark Chocolate", "Confectionery", "Chocolate", 1.0, 42.0, 5.5, "NA", 0, 365, 540, 730, 18, 55, "No", "No", "ambient", "Light, moisture, and odor absorption cause fat/sugar bloom; foil or Met-BOPP"),
    ("Milk Chocolate", "Confectionery", "Chocolate", 1.5, 30.0, 6.0, "NA", 0, 270, 365, 730, 18, 55, "No", "No", "ambient", "High milk fat + sugar; needs moisture, light, and odor barrier"),
    ("Cake Muffins", "Bakery", "Moist Baked", 26.0, 14.0, 6.4, "NA", 0, 5, 14, 180, 25, "NA", "No", "No", "ambient", "High water activity; mold growth prevented by MAP or EVOH/PP barrier"),
    ("Namkeen Sev", "Snacks", "Fried Snack", 2.5, 38.0, 6.0, "NA", 0, 90, 180, 365, 25, 60, "No", "No", "ambient", "High oil content; Met-BOPP or Met-PET with N2 flush prevents rancidity"),
    ("Roasted Makhana", "Snacks", "Puffed Snack", 3.0, 12.0, 6.3, "NA", 0, 60, 120, 365, 25, 55, "No", "No", "ambient", "Ultra-crispy porous structure; absorbs moisture instantly without low WVTR"),
    # Processed, Ready Meals & Condiments
    ("Ready-to-Eat Curry", "Processed", "Retort Meal", 75.0, 10.0, 5.4, "NA", 0, 365, 540, 730, 25, "NA", "No", "No", "ambient", "121C retort sterilization requires PET/Alu/PE or PP/EVOH/PP retort pack"),
    ("Fresh Pasta", "Bakery", "Fresh", 30.0, 2.0, 6.0, "NA", 0, 2, 21, 180, 4, "NA", "No", "No", "chilled", "MAP (CO2+N2) in EVOH/PP tray prevents mold and preserves moisture"),
    ("Hummus", "Processed", "Dip", 65.0, 15.0, 4.5, "NA", 0, 1, 21, 90, 4, "NA", "No", "No", "chilled", "High fat + moisture; oxygen barrier tub prevents surface browning"),
    ("Mango Pulp", "Processed", "Puree", 82.0, 0.3, 3.9, "NA", 0, 365, 540, 730, 25, "NA", "No", "No", "ambient", "Acidic; aseptic bag-in-box, lacquered tinplate can, or glass jar"),
    ("Whole Spices", "Spices", "Whole", 9.0, 4.0, 6.0, "NA", 0, 365, 730, 1825, 25, 60, "No", "No", "ambient", "Essential oil aroma loss; puncture-resistant Met-PET/PE or glass"),
    ("Turmeric Powder", "Spices", "Powder", 8.5, 3.5, 6.1, "NA", 0, 365, 730, 1825, 25, 60, "No", "No", "ambient", "Curcumin degrades under UV light; UV + moisture barrier essential"),
]

NEW_MATERIALS = [
    # id, name, short_name, category, otr_min, otr_max, wvtr_min, wvtr_max, thickness_min, thickness_max, co2_tr_min, co2_tr_max,
    # map_compatible, heat_sealable, recyclable, biodegradable, cost_tier, best_for, avoid_for, description, color_barrier, uv_barrier
    (21, "PET/Alu/PE Tri-Laminate", "PET/Alu/PE", "Laminates", 0.01, 0.08, 0.01, 0.05, 80, 140, 0.05, 0.3, "Yes", "Yes", "No", "No", "High",
     "Retort curries,Ready-to-eat meals,Coffee,Spices,Infant formula", "Fresh produce,Microwave heating,Products needing visibility",
     "3-layer retort-grade foil laminate withstanding 121C sterilization. Near-zero gas and moisture permeability for 12+ month ambient shelf life.", "Yes", "Yes"),
    (22, "PET/PE Laminate", "PET/PE", "Laminates", 30, 90, 2, 8, 50, 110, 100, 350, "Yes", "Yes", "No", "No", "Medium",
     "Frozen prawns,Frozen vegetables,Liquid pouches,Pulses,Basmati rice", "Ultra-high fat long ambient storage,Retort processing",
     "Strong puncture-resistant transparent laminate with good heat-seal strength for frozen foods, grains, and vacuum pouches.", "No", "No"),
    (23, "Metallized PET Film", "Met-PET", "Metallized Film", 0.8, 5, 0.5, 2, 12, 25, 3, 20, "Yes", "No", "Yes", "No", "Medium",
     "Roasted nuts,Spices,Coffee,Namkeen,Dark chocolate", "Fresh produce,Heat-seal monolayer without PE layer",
     "Superior oxygen, moisture, and UV barrier compared to Met-BOPP. Typically laminated to PE for aroma and oil preservation.", "Yes", "Yes"),
    (24, "BOPA/PE Nylon Vacuum Pouch", "BOPA/PE", "Multilayer Film", 15, 45, 3, 10, 65, 130, 60, 180, "Yes", "Yes", "No", "No", "High",
     "Hard cheese,Smoked salmon,Dry fish,Pistachios,Processed meats", "High respiration produce,Ultra-low cost bulk grains",
     "Biaxially oriented polyamide/PE vacuum pouch with exceptional puncture resistance and flex-crack durability for bone-in or sharp foods.", "No", "No"),
    (25, "rPET Thermoformed Tray", "rPET Tray", "Rigid Polymer", 15, 60, 2, 8, 250, 600, 50, 200, "Yes", "Yes", "Yes", "No", "Medium",
     "Blueberries,Strawberries,Pomegranate arils,Fresh cut salads,Dates", "Retort sterilization,High-heat oven meals",
     "Recycled PET rigid clamshell/tray offering high clarity, crush protection, and circular recyclability for delicate berries and fresh-cut produce.", "No", "No"),
    (26, "PBAT/PLA Compostable Film", "PBAT/PLA", "Biodegradable Film", 400, 900, 40, 120, 25, 60, 1200, 3500, "No", "Yes", "No", "Yes", "Medium",
     "Organic produce,Bakery bread,Short shelf-life dry foods,Fruits", "Long shelf-life high-fat snacks,Retort,Frozen liquids",
     "Flexible industrial-compostable bio-blend tougher and less brittle than pure PLA. Ideal eco-friendly pouch for short-to-medium shelf life.", "No", "No"),
    (27, "PHA Biopolymer Film", "PHA Film", "Biodegradable Film", 150, 500, 15, 50, 30, 80, 500, 1500, "No", "Yes", "No", "Yes", "High",
     "Organic snacks,Bakery,Short-term dairy overwrap,Fresh produce", "Ultra-long ambient shelf life,Low-cost commodities",
     "Marine- and soil-biodegradable microbial polymer with noticeably better moisture barrier than PLA or starch films.", "No", "No"),
    (28, "PP/EVOH/PP Retort Tray", "PP/EVOH/PP", "Multilayer Rigid", 0.1, 2, 0.5, 3, 400, 900, 0.5, 8, "Yes", "Yes", "Yes", "No", "High",
     "Ready-to-eat curries,Baby food,Cake muffins,Hummus,Fresh pasta", "Bulk raw grains,Low-margin commodities",
     "Microwaveable high-barrier rigid tray combining PP moisture/heat resistance with an EVOH oxygen barrier core.", "Yes", "No"),
    (29, "Aseptic Paperboard Carton", "Aseptic Carton", "Composite", 0.05, 0.5, 0.05, 0.5, 350, 550, 0.1, 1.5, "No", "Yes", "Yes", "No", "Medium",
     "UHT milk,Fruit juice,Tomato puree,Mango pulp,Liquid dairy", "Solid snacks,Dry powders,Fresh produce",
     "Multi-layer paperboard/PE/aluminum aseptic carton enabling 6-12 month ambient shelf life for sterilized liquids without refrigeration.", "Yes", "Yes"),
    (30, "Glass Jar with Metal Lug Cap", "Glass Jar", "Glass", 0.0, 0.01, 0.0, 0.01, 2000, 5000, 0.0, 0.01, "No", "No", "Yes", "No", "High",
     "Honey,Pickles,Ghee,Mango pulp,Whole spices,Sauces", "Lightweight e-commerce shipping,Frozen liquids",
     "Chemically inert, zero-permeation hermetic container ideal for acidic pickles, hygroscopic honey, and high-fat ghee.", "No", "No"),
    (31, "Lacquered Tinplate Can", "Tinplate Can", "Metal", 0.0, 0.01, 0.0, 0.01, 200, 350, 0.0, 0.01, "No", "No", "Yes", "No", "High",
     "Ghee,Mango pulp,Ready-to-eat curries,Retort fish,Infant formula", "Fresh produce,Uncoated high-acid foods without lacquer",
     "Hermetic food-grade lacquered steel can with total oxygen, moisture, and light exclusion for multi-year ambient storage.", "Yes", "Yes"),
    (32, "Ventilated Corrugated Kraft Box", "Corrugated Box", "Paper Based", 50000, 500000, 500, 2000, 2000, 5000, 100000, 800000, "No", "No", "Yes", "Yes", "Low",
     "Tomatoes,Mangoes,Bananas,Apples,Bulk fresh produce transport", "Liquids,High-fat snacks,Vacuum meat,Wet cold-room storage",
     "Cushioning ventilated corrugated fiberboard box protecting fragile fruits from mechanical bruising during road and sea transit.", "Yes", "Yes"),
]


def infer_commodity_flags(row):
    name = str(row["commodity"]).lower()
    cat = str(row["category"]).lower()
    notes = str(row.get("notes", "")).lower()
    fat = float(row["fat_pct"])
    moisture = float(row["moisture_pct"])

    light_sens = "Yes" if (
        fat >= 15 or "light" in notes or "uv" in notes or "curcumin" in notes
        or "chocolate" in name or "oil" in notes or "potato" in name or "butter" in name or "ghee" in name
    ) else "No"

    odor_sens = "Yes" if (
        cat in ("spices", "beverages", "dairy", "confectionery")
        or "aroma" in notes or "odor" in notes or "butter" in name or "cheese" in name or "tea" in name or "coffee" in name
    ) else "No"

    if fat >= 25 or "rancid" in notes or "oxidation" in notes:
        ox_risk = "High"
    elif fat >= 5 or "oxygen" in notes or "browning" in notes or cat in ("meat and poultry", "seafood"):
        ox_risk = "Moderate"
    else:
        ox_risk = "Low"

    if any(k in name for k in ("dry fish", "pistachio", "walnut", "prawn", "shrimp", "whole spices", "millet")):
        puncture = "High"
    elif cat in ("grains", "pulses", "tree nuts", "oil seeds") or moisture < 15:
        puncture = "Moderate"
    else:
        puncture = "Low"

    return light_sens, odor_sens, ox_risk, puncture


MATERIAL_EXTRA_SPECS = {
    1: ("Low", 145, 5),
    2: ("Medium", 160, 6),
    3: ("Medium", 165, 6),
    4: ("High", 195, 7),
    5: ("Medium", 175, 6),
    6: ("Medium", 220, 5),
    7: ("High", 410, 2),
    8: ("High", 460, 4),
    9: ("Very High", 340, 4),
    10: ("Low", 290, 8),
    11: ("Low", 310, 9),
    12: ("Low", 230, 9),
    13: ("Medium", 210, 6),
    14: ("Medium", 225, 6),
    15: ("High", 480, 4),
    16: ("Low", 150, 7),
    17: ("Medium", 110, 9),
    18: ("High", 85, 10),
    19: ("Medium", 380, 5),
    20: ("Low", 240, 5),
    21: ("Very High", 450, 2),
    22: ("High", 250, 4),
    23: ("High", 260, 5),
    24: ("Very High", 390, 4),
    25: ("High", 215, 8),
    26: ("Medium", 320, 9),
    27: ("Medium", 440, 9),
    28: ("High", 490, 5),
    29: ("High", 280, 7),
    30: ("Very High", 180, 8),
    31: ("Very High", 240, 8),
    32: ("High", 95, 10),
}


def main():
    comm_path = os.path.join(DATA_DIR, "commodity_data.csv")
    mat_path = os.path.join(DATA_DIR, "packaging_materials.csv")

    comm_df = pd.read_csv(comm_path)
    base_cols = [
        "commodity", "category", "subcategory", "moisture_pct", "fat_pct", "ph",
        "respiration_rate_class", "respiration_ml_co2_kg_hr",
        "shelf_life_ambient_days", "shelf_life_chilled_days", "shelf_life_frozen_days",
        "optimal_temp_c", "optimal_rh_pct", "ethylene_producer", "ethylene_sensitive",
        "storage_type_default", "notes"
    ]
    comm_df = comm_df[base_cols]
    existing_names = set(comm_df["commodity"].str.lower().str.strip())

    new_comm_rows = []
    for row in NEW_COMMODITIES:
        if row[0].lower().strip() not in existing_names:
            new_comm_rows.append(dict(zip(base_cols, row)))
            existing_names.add(row[0].lower().strip())

    if new_comm_rows:
        comm_df = pd.concat([comm_df, pd.DataFrame(new_comm_rows)], ignore_index=True)

    flags = comm_df.apply(infer_commodity_flags, axis=1)
    comm_df["light_sensitive"] = [f[0] for f in flags]
    comm_df["odor_sensitive"] = [f[1] for f in flags]
    comm_df["oxidation_risk"] = [f[2] for f in flags]
    comm_df["puncture_risk"] = [f[3] for f in flags]
    comm_df.to_csv(comm_path, index=False)

    mat_df = pd.read_csv(mat_path)
    mat_base_cols = [
        "id", "name", "short_name", "category", "otr_min", "otr_max",
        "wvtr_min", "wvtr_max", "thickness_min", "thickness_max",
        "co2_tr_min", "co2_tr_max", "map_compatible", "heat_sealable",
        "recyclable", "biodegradable", "cost_tier", "best_for", "avoid_for",
        "description", "color_barrier", "uv_barrier"
    ]
    mat_df = mat_df[mat_base_cols]
    existing_ids = set(mat_df["id"].astype(int))

    new_mat_rows = []
    for row in NEW_MATERIALS:
        if int(row[0]) not in existing_ids:
            new_mat_rows.append(dict(zip(mat_base_cols, row)))
            existing_ids.add(int(row[0]))

    if new_mat_rows:
        mat_df = pd.concat([mat_df, pd.DataFrame(new_mat_rows)], ignore_index=True)

    mat_df["puncture_resistance"] = mat_df["id"].astype(int).map(lambda i: MATERIAL_EXTRA_SPECS[i][0])
    mat_df["cost_per_kg_inr"] = mat_df["id"].astype(int).map(lambda i: MATERIAL_EXTRA_SPECS[i][1])
    mat_df["sustainability_score"] = mat_df["id"].astype(int).map(lambda i: MATERIAL_EXTRA_SPECS[i][2])
    mat_df.to_csv(mat_path, index=False)

    print(f"Updated commodity_data.csv: {len(comm_df)} rows, {len(comm_df.columns)} columns")
    print(f"Updated packaging_materials.csv: {len(mat_df)} rows, {len(mat_df.columns)} columns")


if __name__ == "__main__":
    main()
