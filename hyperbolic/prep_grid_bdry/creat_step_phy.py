"""Create physical marching step lengths for hyperbolic grid generation."""
import torch

# k=1 => bottom, k=nz => top
nz = 3001
num_of_step = nz - 1
flag_gradient = 0
file_name = "./step_file_2d.txt"

dh = -10  # Negative sign indicates negative marching direction along z.
step = torch.zeros(num_of_step, dtype=torch.float64)
if flag_gradient:
    incre_layer = 8
    max_ratio = 2
    incre_ratio = torch.exp(
        torch.log(torch.tensor(float(max_ratio), dtype=torch.float64))
        / incre_layer
    )
    step[:10] = dh / 2.0
    start_value = step[9]
    geom_seq = start_value * (
        incre_ratio ** torch.arange(1, incre_layer + 1, dtype=torch.float64)
    )
    step[10:10 + incre_layer] = geom_seq
    step[10 + incre_layer:] = step[10 + incre_layer - 1]
else:
    step[:] = dh

with open(file_name, "w", encoding="utf-8") as fid:
    fid.write(f"# number of step, num_of_step is {num_of_step}\n")
    for i in range(num_of_step):
        fid.write(f"{float(step[i]):.9e} \n")

print(f"nz is {nz}")
print(f"num_of_step is {num_of_step}")
print("Script execution completed.")
