"""Create normalized marching step lengths for the parabolic method."""
import torch

# k=1 => bottom, k=nz => top
nz = 3001
num_of_step = nz - 1
flag_gradient = 0
# If dense layer from top, need flip, because k=nz => top
flag_flip = 1
file_name = "./step_file_2d.txt"

step = torch.zeros(num_of_step, dtype=torch.float64)
if flag_gradient:
    incre_layer = 12
    max_ratio = 3
    incre_ratio = torch.exp(
        torch.log(torch.tensor(float(max_ratio), dtype=torch.float64))
        / incre_layer
    )
    step[:10] = 1
    start_value = step[9]
    geom_seq = start_value * (
        incre_ratio ** torch.arange(1, incre_layer + 1, dtype=torch.float64)
    )
    step[10:10 + incre_layer] = geom_seq
    step[10 + incre_layer:] = step[10 + incre_layer - 1]
    if flag_flip:
        step = step.flip(0)
else:
    step[:] = 1

step_nor = step / torch.sum(step)
if abs(float(torch.sum(step_nor)) - 1.0) > 1e-8:
    raise ValueError("step normalization failed, please check the step settings")

with open(file_name, "w", encoding="utf-8") as fid:
    fid.write(f"# number of step, num_of_step is {num_of_step}\n")
    for i in range(num_of_step):
        fid.write(f"{float(step_nor[i]):.9e} \n")

print(f"nz is {nz}")
print(f"num_of_step is {num_of_step}")
print("Script execution completed.")
