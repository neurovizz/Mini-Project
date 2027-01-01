import pandas as pd

files = {
    "House Pricing": "datasets/house pricing/train.csv",
    "Titanic": "datasets/titanic/train.csv",
    "Iris": "datasets/iris/iris_extended.csv",
    "Mall Customers": "datasets/mall customers/Mall_Customers.csv",
    "Student Performance": "datasets/student performance/StudentPerformanceFactors.csv"
}

for name, path in files.items():
    print("\n" + "=" * 50)
    print(name)

    try:
        df = pd.read_csv(path)
        print("Shape:", df.shape)
        print("Columns:", df.columns.tolist())
        print(df.head(2).to_string())
    except Exception as e:
        print("Error:", e)