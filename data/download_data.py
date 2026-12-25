from pathlib import Path

import fsspec
import pandas as pd
import pyarrow.parquet as pq

def download_and_curate(output_path):
    url = "https://huggingface.co/datasets/openfoodfacts/product-database/resolve/main/food.parquet"
    print(f"Fetching metadata and a subset from {url}...")
    
    columns = [
        'code', 'nova_group', 'additives_n',
        'nutriments', 'categories_tags', 'completeness'
    ]

    fs = fsspec.filesystem("https")
    with fs.open(url) as f:
        pf = pq.ParquetFile(f)
        print(f"Total rows: {pf.metadata.num_rows}, Total row groups: {pf.num_row_groups}")
        
        # Read a good chunk to get ~30k-50k rows
        start_rg = 200
        num_rgs = 30
        
        print(f"Reading row groups {start_rg} to {start_rg + num_rgs}...")
        df = pf.read_row_groups(range(start_rg, start_rg + num_rgs), columns=columns).to_pandas()

    print(f"Initial rows fetched: {len(df)}")
    
    # Filter rows with nova_group
    df = df.dropna(subset=['nova_group'])
    df = df[df['nova_group'].isin([1, 2, 3, 4])]
    
    print(f"Rows after filtering nova_group: {len(df)}")
    
    if len(df) == 0:
        print("No valid rows found in this sample. Try different row groups.")
        return

    print("Flattening nutriments...")
    
    target_nutrients = {
        'energy-kcal': 'energy_kcal_100g',
        'fat': 'fat_100g',
        'saturated-fat': 'saturated_fat_100g',
        'carbohydrates': 'carbohydrates_100g',
        'sugars': 'sugars_100g',
        'proteins': 'proteins_100g',
        'fiber': 'fiber_100g',
        'salt': 'salt_100g'
    }

    def extract_nutriments(nutr_list):
        res = {v: 0.0 for v in target_nutrients.values()}
        if nutr_list is not None:
            for item in nutr_list:
                name = item.get('name')
                val = item.get('100g')
                if name in target_nutrients and val is not None:
                    res[target_nutrients[name]] = float(val)
        return res

    nutr_data = df['nutriments'].apply(extract_nutriments)
    nutr_df = pd.DataFrame(nutr_data.tolist(), index=df.index)
    
    final_df = pd.concat([
        df[['code', 'nova_group', 'additives_n', 'categories_tags', 'completeness']],
        nutr_df
    ], axis=1)
    
    # Final cleaning
    final_df['nova_group'] = final_df['nova_group'].astype(int)
    final_df['additives_n'] = final_df['additives_n'].fillna(0).astype(int)
    
    # Extract first category tag for main_category
    def get_main_cat(tags):
        if tags is not None and len(tags) > 0:
            # Usually the first one is the most generic or specific enough
            # We take the last one or first one? Let's take the first one.
            return tags[0].replace('en:', '').replace('fr:', '')
        return 'unknown'
    
    final_df['main_category'] = final_df['categories_tags'].apply(get_main_cat)
    final_df = final_df.drop(columns=['categories_tags'])
    
    print(f"Final shape: {final_df.shape}")
    final_df.to_parquet(output_path, compression='gzip')
    print(f"Saved to {output_path}")

if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "food_sample.parquet"
    download_and_curate(str(out))
