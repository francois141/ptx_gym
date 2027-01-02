from ptx_gym import (
    dump_kernel_assembly,
    evaluate_candidate,
    get_kernel_data,
    list_kernels,
)

KERNEL_ID = "ReLUFloat16Kernel"


def section(title):
    print(f"\n=== {title} ===")


section("Available kernels")
kernels = list_kernels()
print(f"{len(kernels)} kernels: {', '.join(kernels)}")

# The first call tunes the Triton baseline. Later calls reuse its configuration.
data = get_kernel_data(KERNEL_ID)

section(f"Triton source ({KERNEL_ID})")
print(data["source"])

section("Compilation contract")
system = data["system"]

assembly_name = system["assembly"].upper()
threads_per_block = data["num_warps"] * system["warp_size"]

if system["backend"] == "hip":
    version = f"{system['triple']}, code object v{system['version']}"
else:
    version = f"PTX {system['version']}"

print(f"target:           {system['target']} ({version}, {system['address_size']}-bit)")
print(f"num_warps:        {data['num_warps']} ({threads_per_block} threads per block)")
print(f"constexpr values: {data['constexpr_values']}")
print(f"{assembly_name} signature:")

for parameter in data["signature"]:
    print(f"  {parameter['argument_type']:<6} {parameter['name']}")

# Replace Triton's assembly with your model's candidate to evaluate it.
assembly = dump_kernel_assembly(KERNEL_ID)
result = evaluate_candidate(
    KERNEL_ID,
    {"assembly": assembly, "num_threads_x": threads_per_block},
)

section("Evaluation result")
print(f"passed:  {result['passed']}")
print(f"message: {result['message']}")
if result["passed"]:
    print(
        f"latency: {result['p50']:.4f} ms candidate vs "
        f"{result['triton_p50']:.4f} ms Triton (p50)"
    )
    print(f"speedup: {result['speedup_vs_triton']:.3f}x")
