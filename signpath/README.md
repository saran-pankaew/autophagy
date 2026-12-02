```Python
from signpath import load_node_effects, run_signpath

# Option A: Load saved results
eff = load_node_effects("results/signpath_sept26_autop_digestion.csv")

# 1. Fast O(1) Lookups (~45 nanoseconds)
print(eff["MTOR"])                    # -> 'Repressor'
print(eff["MTOR"] == "Repressor")      # -> True
print(eff["MTOR"].path_length)         # -> 7
print(eff["BECN1"].classification)     # -> 'Activator'
print(eff["BECN1"].paths[0])           # -> 'BECN1-(+)->PIK3C3-(+)->...->Autop_digestion'

# 2. Fast list aggregations
print(eff.activators)                  # ['AMBRA1', 'ATG13', 'BECN1', 'ULK1', ...]
print(eff.repressors)                  # ['AKT1', 'BCL2', 'MTOR', ...]
print(eff.summary())                   # {'Activator': 36, 'Repressor': 25, ...}

# 3. Optional Pandas DataFrame export (for notebook plots)
df = eff.to_dataframe()

# Option B: Run dynamically on any model and target directly from Python
new_eff = run_signpath(
    model="model/autophagy_september26/Autophagy_and_apoptosis_Sept26.bnet",
    target="Autop_digestion"
)

# Option C: Query a specific (source -> target) pair while excluding intermediate relay nodes
pair_eff = run_signpath(
    model="model/autophagy_september26/Autophagy_and_apoptosis_Sept26.bnet",
    target="MTOR",
    source="ULK1",
    exclude=["PRKA"],
)
print(pair_eff["ULK1"])                  # -> 'Repressor' (len 8, avoiding PRKA)
```
