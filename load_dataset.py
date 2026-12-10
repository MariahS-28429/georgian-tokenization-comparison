from datasets import load_dataset
ds = load_dataset("openlanguagedata/flores_plus", "kat_Geor", split="devtest")
sample = ds.shuffle(seed=47).select(range(100))
sample.to_csv("Project/georgian_sample.csv")
ds.to_csv("Project/georgian.csv")