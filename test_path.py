import os
print("Current Working Directory:", os.getcwd())
if os.path.exists("data/processed"):
    print("Files in data/processed:", os.listdir("data/processed"))
else:
    print("Directory data/processed DOES NOT EXIST!")
