"""Simple GPU smoke-test for TVNet workspace.
Prints CUDA availability, device count and names, and attempts a small allocation on CUDA.
"""
import sys
import torch

def main():
    print("torch version:", torch.__version__)
    cuda_avail = torch.cuda.is_available()
    print("cuda available:", cuda_avail)
    print("cuda device count:", torch.cuda.device_count())
    if cuda_avail and torch.cuda.device_count() > 0:
        for i in range(torch.cuda.device_count()):
            try:
                name = torch.cuda.get_device_name(i)
            except Exception:
                name = f"device_{i}"
            print(f"  device {i}: {name}")
        try:
            dev = torch.device('cuda:0')
            t = torch.randn((2, 2), device=dev)
            print("Allocated test tensor on cuda:0 ->", t)
        except Exception as e:
            print("Failed to allocate on GPU:", repr(e))
            sys.exit(2)
    else:
        print("No CUDA-capable device detected. This machine will run on CPU.")

if __name__ == '__main__':
    main()
