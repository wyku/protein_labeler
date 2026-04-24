import pandas as pd

df = pd.read_csv('EMDB_search_results.csv')

# Filter: has fitted_pdbs
df = df[df["fitted_pdbs"].notna()]

# Filter: exclude rna/dna/tissue/other
df = df[~df["sample_type"].str.contains('rna|dna|tissue|virus|other', case=False, na=False)]

# Filter: resolution <= 6A
df = df[df["resolution"] <= 6]

# Split fitted_pdbs by comma and expand to multiple rows
rows = []
for _, row in df.iterrows():
    pdb_ids = str(row["fitted_pdbs"]).split(",")
    for pdb_id in pdb_ids:
        pdb_id = pdb_id.strip()
        if pdb_id:
            new_row = row.copy()
            new_row["fitted_pdbs"] = pdb_id
            rows.append(new_row)

df = pd.DataFrame(rows)

print(len(df))
df.to_csv('EMDB_search_results_filtered.csv', index=False)