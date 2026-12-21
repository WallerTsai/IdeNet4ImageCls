import os
import splitfolders


input_dir = os.path.join(os.getcwd(), "flower_images")
output_dir = os.path.join(os.getcwd(), "flower")

print(input_dir)
print(output_dir)

splitfolders.ratio(
    input_dir,
    output=output_dir,
    seed=78,
    ratio=(0.8, 0.1, 0.1),
    move=False,
)

input_dir = os.path.join(os.getcwd(), "animal_images")
output_dir = os.path.join(os.getcwd(), "animal")

print(input_dir)
print(output_dir)

splitfolders.ratio(
    input_dir,
    output=output_dir,
    seed=78,
    ratio=(0.8, 0.1, 0.1),
    move=False,
)
