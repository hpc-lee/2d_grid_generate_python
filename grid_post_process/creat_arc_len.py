"""Create a normalized cumulative arc-length file for stretching."""
import torch

# k=1 => bottom, k=nz => top
nz = 601
num_of_step = nz - 1
flag_gradient = 0
flag_flip = 1
file_name = "./arc_len_file1.txt"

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
arc_len = torch.zeros(nz, dtype=torch.float64)
for i in range(1, nz):
    arc_len[i] = arc_len[i - 1] + step_nor[i - 1]
if abs(float(arc_len[nz - 1]) - 1.0) > 1e-8:
    raise ValueError("step normalization failed, please check the step settings")

with open(file_name, "w", encoding="utf-8") as fid:
    fid.write(f"# number of nz is {nz}\n")
    for i in range(nz):
        fid.write(f"{float(arc_len[i]):.9e} \n")

print(f"nz is {nz}")
print("Script execution completed.")
